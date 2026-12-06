"""Opt-in request-local vLLM RNG; legacy mode leaves engine methods untouched."""
from collections import Counter
import copy
import hashlib
import json


def validate_mode(mode, base):
    if mode not in ('legacy', 'request_v1'):
        raise ValueError('rollout seed mode must be legacy or request_v1')
    if type(base) is not int or base < 0:
        raise ValueError('rollout seed base must be a nonnegative integer')


def prompt_ids(prompt):
    values = prompt.get('prompt_token_ids') if isinstance(prompt, dict) else prompt
    if not isinstance(values, (list, tuple)) or not values or any(type(x) is not int for x in values):
        raise ValueError('request_v1 requires explicit nonempty prompt token IDs')
    return list(values)


class RequestSeedController:
    def __init__(self, generation, case_id, base):
        if getattr(generation, 'mode', None) != 'colocate':
            raise ValueError('request_v1 currently supports colocate mode only')
        if getattr(generation, 'tensor_parallel_size', 1) != 1:
            raise ValueError('request_v1 diagnostic supports one GPU per worker')
        self.generation = generation
        self.engine = generation.llm
        self.case_id, self.base = int(case_id), base
        self.batch_index = -1
        self.active = False
        self.counts = Counter()
        self.events = []
        self.old_generation = generation.generate
        self.old_engine = self.engine.generate
        generation.generate = self.generate
        self.engine.generate = self.engine_generate

    def generate(self, *args, **kwargs):
        if self.active:
            raise RuntimeError('Nested request-seed generation context')
        self.batch_index += 1
        self.counts.clear()
        self.active = True
        try:
            return self.old_generation(*args, **kwargs)
        finally:
            self.active = False

    def engine_generate(self, *args, **kwargs):
        if not self.active:
            return self.old_engine(*args, **kwargs)
        positions = list(args)
        prompts = kwargs.get('prompts', positions[0] if positions else None)
        params = kwargs.get('sampling_params', positions[1] if len(positions)>1 else None)
        if not isinstance(prompts, (list, tuple)) or params is None:
            raise ValueError('Unsupported engine.generate call for request_v1')
        originals = params if isinstance(params, (list, tuple)) else [params]*len(prompts)
        if len(originals) != len(prompts):
            raise ValueError('SamplingParams must align with prompts')
        seeded = []
        for prompt, original in zip(prompts, originals):
            if getattr(original, 'n', 1) != 1:
                raise ValueError('request_v1 requires flattened n=1 rollout requests')
            token_hash = hashlib.sha256(json.dumps(prompt_ids(prompt), separators=(',', ':')).encode()).hexdigest()
            replica = self.counts[token_hash]
            self.counts[token_hash] += 1
            identity = ['request_v1', self.base, self.case_id, self.batch_index, token_hash, replica]
            seed = int.from_bytes(hashlib.sha256(json.dumps(identity).encode()).digest()[:4], 'big')
            item = copy.deepcopy(original)
            item.seed = seed
            # SamplingParams uses cached_property; a copied RANDOM value must
            # not override the newly explicit request seed.
            if hasattr(item, '__dict__'):
                item.__dict__.pop('sampling_type', None)
            seeded.append(item)
            self.events.append(dict(case_id=self.case_id, generation_index=self.batch_index,
                                    prompt_sha256=token_hash, replica=replica, seed=seed))
        if 'sampling_params' in kwargs:
            kwargs = dict(kwargs, sampling_params=seeded)
        else:
            positions[1] = seeded
        return self.old_engine(*positions, **kwargs)

    def close(self):
        self.generation.generate = self.old_generation
        self.engine.generate = self.old_engine


def install(trainer, *, mode, case_id, base=3407):
    validate_mode(mode, base)
    if mode == 'legacy':
        return None
    if case_id is None:
        raise ValueError('request_v1 requires an explicit case ID')
    controller = RequestSeedController(trainer.vllm_generation, case_id, base)
    trainer._ske_request_seed_controller = controller
    return controller
