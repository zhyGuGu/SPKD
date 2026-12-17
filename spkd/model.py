from contextlib import contextmanager
from hashlib import blake2b
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .trace_sampling import SAMPLING_OPTIONS, encode_prompt


class AdapterModel:
    def __init__(self, base, tokenizer):
        from peft import LoraConfig, get_peft_model

        self.tokenizer = tokenizer
        self.seq2seq = base.config.is_encoder_decoder
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        if self.eos is None:
            raise ValueError("A natural EOS token is required")
        base.config.use_cache = False
        for module in base.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
            for key in ("dropout", "attention_dropout"):
                if isinstance(getattr(module, key, None), float):
                    setattr(module, key, 0.0)
        targets = (["q", "k", "v", "o", "wi", "wi_0", "wi_1", "wo"] if self.seq2seq else
                   ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        config = LoraConfig(r=8, lora_alpha=32, lora_dropout=0.0, bias="none",
                            target_modules=targets,
                            task_type="SEQ_2_SEQ_LM" if self.seq2seq else "CAUSAL_LM")
        self.fingerprint = f"fixture-{base.config.model_type}"
        self.net = get_peft_model(base, config)
        self.net.add_adapter("previous", config)
        self.device = next(base.parameters()).device
        if self.device.type == "cuda" and not self.seq2seq:
            self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.freeze_a = False
        self.student()

    @classmethod
    def local(cls, folder, device):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        if config.model_type not in {"qwen2", "qwen3", "t5", "llama"}:
            raise ValueError("Expected Qwen2.5, Qwen3, T5 or Llama")
        kind = AutoModelForSeq2SeqLM if config.is_encoder_decoder else AutoModelForCausalLM
        dtype = torch.float32 if config.is_encoder_decoder or device == "cpu" else torch.bfloat16
        base = kind.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                    use_safetensors=True, dtype=dtype).to(device)
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        result = cls(base, tok)

        fingerprint = blake2b(digest_size=16)
        for path in sorted(Path(folder).iterdir()):
            if path.suffix not in {".json", ".safetensors", ".model", ".txt"} or not path.is_file():
                continue
            if path.suffix == ".json" and path.name not in {
                "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                "special_tokens_map.json", "added_tokens.json", "model.safetensors.index.json"
            }:
                continue
            part = blake2b(digest_size=16)
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    part.update(chunk)
            fingerprint.update(path.name.encode() + part.digest())
        result.fingerprint = fingerprint.hexdigest()
        return result

    def weights(self, name="default"):
        return {key: p for key, p in self.net.named_parameters()
                if f".{name}." in key and (".lora_A." in key or ".lora_B." in key)}

    def student(self):
        self.net.set_adapter("default")
        self.net.train()
        params = self.weights()
        for key, p in self.net.named_parameters():
            p.requires_grad_(key in params and not (self.freeze_a and ".lora_A." in key))
        if not params or any(p.dtype != torch.float32 for p in params.values()):
            raise RuntimeError("Expected float32 LoRA factors")

    @torch.no_grad()
    def snapshot(self):
        old = self.weights("previous")
        for key, p in self.weights().items():
            old[key.replace(".default.", ".previous.")].copy_(p)

    @contextmanager
    def previous(self):
        try:
            self.net.set_adapter("previous")
            self.net.eval().requires_grad_(False)
            with torch.no_grad():
                yield
        finally:
            self.student()

    def save(self, path):
        save_file({k: p.detach().cpu().contiguous() for k, p in self.weights().items()}, str(path))

    @torch.no_grad()
    def load(self, path):
        saved = load_file(str(Path(path)), device="cpu")
        self.load_weights(saved)

    @torch.no_grad()
    def load_weights(self, saved):
        weights = self.weights()
        if not isinstance(saved, dict) or saved.keys() != weights.keys():
            raise ValueError("Incompatible adapter")
        for key, p in weights.items():
            value = saved[key]
            if (not isinstance(value, torch.Tensor) or value.shape != p.shape or value.dtype != p.dtype
                    or not torch.isfinite(value).all()):
                raise ValueError("Invalid adapter tensor")
        for key, p in weights.items():
            p.copy_(saved[key])

    def encode(self, prompt, text, *, trace=False):
        if self.seq2seq:
            return self.tokenizer.encode(prompt.replace("{text}", text), truncation=True, max_length=512)
        if trace:
            return encode_prompt(self.tokenizer, prompt, text)
        cap = 512
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > cap:
            keep = text[text.rfind("\nQuestion:"):] if "\nQuestion:" in text else ""
            n = len(self.tokenizer.encode(keep, add_special_tokens=False))
            if n >= cap:
                raise ValueError("Question exceeds input budget")
            text = self.tokenizer.decode(ids[:cap - n], clean_up_tokenization_spaces=False) + keep
        return self.tokenizer.encode(prompt.replace("{text}", text), add_special_tokens=False)

    def target(self, label, *, trace=False):
        text = label if self.seq2seq or trace else " " + label
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or self.eos in ids:
            raise ValueError("Invalid target")
        return tuple((ids + [self.eos])[:256] if trace else ids + [self.eos])

    def pad_rows(self, rows, *, left, fill):
        batch = torch.full((len(rows), max(map(len, rows))), fill, device=self.device, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for i, row in enumerate(rows):
            start = batch.shape[1] - len(row) if left else 0
            batch[i, start:start + len(row)] = torch.tensor(row, device=self.device)
            mask[i, start:start + len(row)] = 1
        return batch, mask

    def sites(self, examples):
        core = self.net.get_base_model()
        if self.seq2seq:
            ids, mask = self.pad_rows([x for x, y in examples], left=False, fill=self.pad)
            targets, valid = self.pad_rows([y for x, y in examples], left=False, fill=-100)
            logits = self.net(input_ids=ids, attention_mask=mask,
                              decoder_input_ids=core._shift_right(targets), use_cache=False).logits
            return logits[valid.bool()], targets[valid.bool()]
        ids, mask = self.pad_rows([x + list(y) for x, y in examples], left=True, fill=self.pad)
        hidden = core.model(input_ids=ids, attention_mask=mask, use_cache=False,
                            return_dict=True).last_hidden_state
        sites = [(i, j) for i, (_, y) in enumerate(examples)
                 for j in range(ids.shape[1] - len(y) - 1, ids.shape[1] - 1)]
        i, j = torch.tensor(sites, device=self.device).T
        return core.lm_head(hidden[i, j]), ids[i, j + 1]

    @torch.inference_mode()
    def generate(self, prompts, limit, sample=False, min_new_tokens=0):
        from transformers import GenerationConfig

        self.net.eval()
        ids, mask = self.pad_rows(prompts, left=not self.seq2seq, fill=self.pad)
        options = dict(SAMPLING_OPTIONS, min_new_tokens=min_new_tokens) if sample else {}
        config = GenerationConfig(do_sample=sample, num_beams=1, max_new_tokens=limit,
                                  eos_token_id=self.eos, pad_token_id=self.pad,
                                  decoder_start_token_id=getattr(self.net.config, "decoder_start_token_id", None),
                                  forced_eos_token_id=None, use_cache=True, **options)
        generated = self.net.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        offset = 1 if self.seq2seq else ids.shape[1]
        for seq in generated[:, offset:].tolist():
            yield tuple(seq[:seq.index(self.eos) + 1] if self.eos in seq else seq)
