"""Score completion prefixes using the calibrated text cones."""

import json
import hashlib
import math
import os
from pathlib import Path
import re
import time

import torch
from . import hierarchical_cones as H


PREVIOUS_CONTEXT_TOKENS = 32
MAX_ENCODER_TOKENS = 384
_SENTENCE_BOUNDARY = re.compile(
    r"""(?:[.!?]+["'”’\)\]]*(?=\s|$)|[。！？]+[”’」』）】]*)(?:[ \t]*\n+)?|\n+"""
)
_CLAUSE_BOUNDARY = re.compile(r"[,;:](?=\s|$)|[，；：、]")


def distance(x, y):
    squared = (x - y).square().sum(-1)
    denominator = (1 - x.square().sum(-1)) * (1 - y.square().sum(-1))
    return torch.acosh(
        (1 + 2 * squared / denominator.clamp_min(1e-15)).clamp_min(1 + 1e-12)
    )


def protected_score(g, n, q, epsilon, old):
    eg = H.clearance(g[None], q[:, None])
    en = H.clearance(n[None], q[:, None])
    outside = en.clamp_min(0)
    far = distance(q[:, None], n[None]) > epsilon
    scores = (eg < 0) * far * outside / (outside + 0.1)
    dn = distance(q[:, None], n[None])
    do = distance(q[:, None], old[None])
    scores = scores * ((dn - do) / (dn + do + 1e-12)).clamp_min(0)
    return scores


def prefix_tasks(completions, mask, tokenizer, stride=1):
    """Index t sees only completion tokens <t; no future token or prompt leakage."""
    tasks = []
    for row in range(len(mask)):
        ids = []
        last = None
        for t in range(mask.shape[1]):
            if not bool(mask[row, t]):
                continue
            if ids and ((len(ids) - 1) % stride == 0):
                text = tokenizer.decode(ids, skip_special_tokens=True)
                if text.strip():
                    tasks.append((row, t, text))
                    last = t
            elif ids and last is not None:
                tasks.append((row, t, None))
            ids.append(int(completions[row, t]))
    return tasks


def semantic_prefix_context(prefix, encoder_tokenizer):
    """Keep the current clause and a bounded suffix of the preceding context."""
    sentence_ends = [match.end() for match in _SENTENCE_BOUNDARY.finditer(prefix)]
    current_sentence_start = sentence_ends[-1] if sentence_ends else 0
    previous_sentence_start = sentence_ends[-2] if len(sentence_ends) > 1 else 0
    current_clause_start = max(
        (
            match.end()
            for match in _CLAUSE_BOUNDARY.finditer(prefix, current_sentence_start)
        ),
        default=current_sentence_start,
    )
    preceding = prefix[previous_sentence_start:current_clause_start]
    if not preceding:
        return prefix[current_clause_start:]

    # Use encoder token offsets to keep the original text and punctuation.
    offsets = encoder_tokenizer(
        preceding,
        add_special_tokens=False,
        truncation=True,
        max_length=PREVIOUS_CONTEXT_TOKENS,
        return_offsets_mapping=True,
    )["offset_mapping"]
    context_start = previous_sentence_start + (offsets[0][0] if offsets else 0)
    return prefix[context_start:]


class TextConeOPDController:
    def __init__(
        self,
        tokenizer,
        *,
        artifact,
        case_id,
        gamma,
        stride=1,
        trace_dir=None,
        references=None,
    ):
        from transformers import AutoModel, AutoTokenizer

        if not math.isfinite(gamma) or gamma <= 0 or stride < 1:
            raise ValueError("Positive finite gamma and positive stride required")
        root = Path(artifact)
        bundle = json.loads((root / "bundle.json").read_text())
        checkpoint = root / bundle["checkpoint"]
        if (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            != bundle["checkpoint_sha256"]
        ):
            raise ValueError("Text cone checkpoint hash mismatch")
        if bundle.get("score_mode") != "old_new_contrast":
            raise ValueError("Expected an Old/New contrast bundle")
        key = str(case_id)
        if key not in bundle["cases"]:
            raise ValueError(f"Uncalibrated case {case_id}")
        case = bundle["cases"][key]
        normalize = lambda text: " ".join(text.casefold().split()).rstrip(".!?")
        expected = {
            (normalize(p["old"]), normalize(p["new"])) for p in case["references"]
        }
        actual = {
            (normalize(p["old"]), normalize(p["new"])) for p in (references or [])
        }
        if expected != actual:
            raise ValueError(
                "Calibrated anchors do not match current requested rewrites"
            )
        self.tokenizer = tokenizer
        self.gamma = gamma
        self.stride = stride
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(
            bundle["model"],
            local_files_only=True,
            use_fast=True,
            truncation_side="left",
        )
        # Loading an auxiliary model must not advance the student's RNG stream.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.encoder = (
                AutoModel.from_pretrained(bundle["model"], local_files_only=True)
                .cuda()
                .eval()
            )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            expected = {
                k
                for k in self.encoder.state_dict()
                if ".layer.10." in k or ".layer.11." in k
            }
            if set(state) != expected:
                raise ValueError("Expected exactly the two trained MPNet layers")
            self.encoder.load_state_dict(state, strict=False)
            self.encoder.requires_grad_(False)
        self.general = torch.tensor(case["general"], dtype=torch.float64)
        self.new = torch.tensor(case["new"], dtype=torch.float64)
        self.epsilon = torch.tensor(case["epsilon"], dtype=torch.float64)
        self.old = torch.tensor(case["old"], dtype=torch.float64)
        if self.old.shape != self.new.shape or not bool(torch.isfinite(self.old).all()):
            raise ValueError("Invalid contrast Old anchors")
        H.aperture(self.old)
        self.cache = {}  # Compatibility with existing trace interface; anchors fixed.
        self.stats = dict(calls=0, prefixes=0, truncated=0, seconds=0.0)
        self.trace_path = None
        self._last_tasks = []
        if trace_dir:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            self.trace_path = (
                Path(trace_dir) / f"text_cone_case{case_id}_pid{os.getpid()}.jsonl"
            )

    @torch.inference_mode()
    def compute(self, inputs):
        start = time.monotonic()
        mask = inputs["completion_mask"].bool()
        tasks = [
            (
                row,
                position,
                semantic_prefix_context(text, self.encoder_tokenizer)
                if text is not None
                else None,
            )
            for row, position, text in prefix_tasks(
                inputs["completion_ids"].cpu(), mask.cpu(), self.tokenizer, self.stride
            )
        ]
        self._last_tasks = tasks
        scores = torch.zeros(mask.shape, dtype=torch.float32)
        real = [(r, t, text) for r, t, text in tasks if text is not None]
        for offset in range(0, len(real), 32):
            part = real[offset : offset + 32]
            texts = [v[2] for v in part]
            lengths = [len(self.encoder_tokenizer(t)["input_ids"]) for t in texts]
            self.stats["truncated"] += sum(n > MAX_ENCODER_TOKENS for n in lengths)
            batch = self.encoder_tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_ENCODER_TOKENS,
                return_tensors="pt",
            ).to(self.encoder.device)
            hidden = self.encoder(**batch).last_hidden_state
            keep = batch["attention_mask"].unsqueeze(-1)
            v = (hidden * keep).sum(1) / keep.sum(1)
            q = H.legal_map(v.double().cpu() / math.sqrt(v.shape[-1]))
            values = (
                protected_score(self.general, self.new, q, self.epsilon, old=self.old)
                .max(-1)
                .values
            )
            for (r, t, _), value in zip(part, values):
                scores[r, t] = value
        for r, t, text in tasks:
            if text is None:
                scores[r, t] = scores[r, t - 1]
        scores *= mask.cpu()
        scores = scores.to(mask.device)
        self.stats["calls"] += 1
        self.stats["prefixes"] += len(real)
        self.stats["seconds"] += time.monotonic() - start
        if self.trace_path and self.stats["calls"] in {1, 5, 20, 40, 80}:
            top = sorted(real, key=lambda v: float(scores[v[0], v[1]]), reverse=True)[
                :6
            ]
            with self.trace_path.open("a") as handle:
                handle.write(
                    json.dumps(
                        dict(
                            stats=self.stats,
                            examples=[
                                dict(
                                    row=r,
                                    decision=t,
                                    prefix=text,
                                    score=float(scores[r, t]),
                                )
                                for r, t, text in top
                            ],
                        )
                    )
                    + "\n"
                )
        return torch.exp(-self.gamma * scores).detach(), scores.detach()

    def trace_retained(self, scores, retained):
        """Diagnostic only: explicitly distinguish post-Hard decision tokens."""
        if not self.trace_path or self.stats["calls"] not in {1, 5, 20, 40, 80}:
            return
        scores = scores.detach().cpu()
        retained = retained.detach().bool().cpu()
        rs = [
            (r, t, text)
            for r, t, text in self._last_tasks
            if text is not None and bool(retained[r, t])
        ]
        top = sorted(rs, key=lambda v: float(scores[v[0], v[1]]), reverse=True)[:8]
        with self.trace_path.open("a") as handle:
            handle.write(
                json.dumps(
                    dict(
                        kind="hard_retained",
                        call=self.stats["calls"],
                        retained=int(retained.sum()),
                        active=int(((scores > 0) & retained).sum()),
                        examples=[
                            dict(
                                row=r,
                                decision=t,
                                prefix=text,
                                score=float(scores[r, t]),
                            )
                            for r, t, text in top
                        ],
                    )
                )
                + "\n"
            )
