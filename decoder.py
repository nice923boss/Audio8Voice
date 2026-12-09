"""Replay one whole Audio8 decode frame as a CUDA graph (batch 1).

Eager generate() launches ~3000 small kernels per audio frame; on Windows (WDDM)
launch overhead dominates (RTF ~3.4). This captures slow step + semantic sampling
+ 10 fast codebook steps once, then replays it per frame (RTF 0.6~0.8).
Ported from OpenCatVoice/spikes/scripts/audio8_graph.py (see AUDIO8_SPIKE.md).
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def _sample(scores: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(scores, dim=-1)
    noise = -torch.log(torch.rand(probabilities.shape, dtype=probabilities.dtype, device=probabilities.device))
    return torch.argmax(probabilities / noise, dim=-1)


class GraphDecoder:
    def __init__(self, model, top_k: int = 50, top_p: float = 0.95, temperature: float = 0.8):
        self.m = model
        cfg = model.config
        self.cfg = cfg
        device = model.device
        dtype = next(model.parameters()).dtype
        self.top_k, self.top_p, self.temperature = top_k, top_p, temperature
        nc = cfg.num_codebooks
        model._setup_generation_caches(1, cfg.max_seq_len, dtype)

        self.logits = torch.zeros(1, cfg.vocab_size, dtype=dtype, device=device)
        self.hidden = torch.zeros(1, 1, cfg.dim, dtype=dtype, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.previous = torch.zeros(1, cfg.ras_window_size, dtype=torch.long, device=device)
        self.mask = torch.ones(1, cfg.max_seq_len, dtype=torch.long, device=device)
        self.semantic = torch.zeros(1, dtype=torch.long, device=device)
        self.frame = torch.zeros(1, nc, dtype=torch.long, device=device)
        self.sem_ranks = torch.arange(cfg.vocab_size, device=device)
        self.book_ranks = torch.arange(cfg.codebook_size, device=device)
        self.fast_pos = [torch.tensor([i], device=device) for i in range(nc)]
        ones = torch.ones(1, nc, dtype=torch.bool, device=device)
        self.fast_mask = [model._causal_mask(ones, p, nc) for p in self.fast_pos]
        self.fast_rope = [model.fast_freqs_cis[p] for p in self.fast_pos]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    def _scores(self, scores: torch.Tensor, ranks: torch.Tensor, top_p: float, temperature: float) -> torch.Tensor:
        # Same order as ArkttsLegacyTopKTopPLogitsProcessor + temperature, without host->device scalars.
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        cumulative = torch.cumsum(torch.softmax(sorted_scores, dim=-1), dim=-1)
        remove_sorted = (cumulative > top_p) | (ranks >= self.top_k)
        remove_sorted[..., 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(1, sorted_indices, remove_sorted)
        return scores.masked_fill(remove, float("-inf")) / max(temperature, 1e-5)

    def _fast(self, hidden: torch.Tensor, position: int) -> torch.Tensor:
        for layer in self.m.fast_layers:
            hidden = layer(hidden, self.fast_rope[position], self.fast_mask[position], self.fast_pos[position])
        return self.m.fast_output(self.m.fast_norm(hidden))[:, -1]

    def _step(self) -> None:
        m, cfg = self.m, self.cfg
        begin, end, eos = cfg.semantic_begin_id, cfg.semantic_end_id, cfg.eos_token_id
        filtered = torch.full_like(self.logits, float("-inf"))
        filtered[:, begin : end + 1] = self.logits[:, begin : end + 1]
        filtered[:, eos] = self.logits[:, eos]
        normal = _sample(self._scores(filtered, self.sem_ranks, self.top_p, self.temperature))
        high = _sample(self._scores(filtered, self.sem_ranks, cfg.ras_top_p, cfg.ras_temperature))
        repeated = (self.previous == normal[:, None]).any(dim=1)
        is_semantic = (normal >= begin) & (normal <= end)
        semantic = torch.where(repeated & is_semantic, high, normal)

        self._fast(m.fast_project_in(self.hidden), 0)
        current = (semantic - begin).clamp(0, cfg.codebook_size - 1)
        books = [current]
        hidden = m.fast_embeddings(current)[:, None]
        for position in range(1, cfg.num_codebooks):
            scores = self._scores(self._fast(hidden, position), self.book_ranks, self.top_p, self.temperature)
            current = _sample(scores)
            books.append(current)
            hidden = m.fast_embeddings(current)[:, None]
        codebooks = torch.stack(books, dim=1)

        self.semantic.copy_(semantic)
        self.frame.copy_(codebooks)
        self.previous.copy_(torch.cat((self.previous[:, 1:], semantic[:, None]), dim=1))
        column = torch.cat((semantic[:, None], codebooks), dim=1).unsqueeze(-1)
        with sdpa_kernel(SDPBackend.MATH):
            logits, slow_hidden = m._slow_step(column, self.pos, self.pos[:, None], self.mask)
        self.logits.copy_(logits)
        self.hidden.copy_(slow_hidden)
        self.pos.add_(1)

    @torch.inference_mode()
    def generate(self, inputs: dict, max_new_tokens: int = 1024) -> tuple[torch.Tensor, bool]:
        m = self.m
        prompt, prompt_mask = m._prepare_prompt(**inputs)
        width = prompt.shape[-1]
        position_ids = prompt_mask.cumsum(-1).sub(1).clamp_min(0)
        logits, slow_hidden = m._slow_step(prompt, torch.arange(width, device=m.device), position_ids, prompt_mask)
        self.logits.copy_(logits)
        self.hidden.copy_(slow_hidden)
        self.pos.fill_(width)
        self.previous.zero_()
        frames = []
        finished = False
        for step in range(min(max_new_tokens, self.cfg.max_seq_len - width)):
            self.graph.replay()
            if step == 0:
                self.previous.zero_()  # eager generate() leaves the window empty after the first frame
            if int(self.semantic.item()) == self.cfg.eos_token_id:
                finished = True
                break
            frames.append(self.frame.clone())
        codes = torch.stack(frames, dim=2) if frames else torch.empty(1, self.cfg.num_codebooks, 0, dtype=torch.long, device=m.device)
        return codes, finished
