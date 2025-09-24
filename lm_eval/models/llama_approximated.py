from lm_eval.api.model import LM
from transformers import AutoTokenizer
import torch
from attention_approximation.modeling_llama_approximated import LlamaForCausalLM as StudentModel
from attention_approximation.modeling_llama import LlamaForCausalLM as TeacherModel
from lm_eval.api.registry import register_model


@register_model("llama_approximated", "approximated_attention")
class LlamaApproximatedLM(LM):
    def __init__(self, model, tokenizer, device="cuda"):
        super().__init__()
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    @classmethod
    def create_from_arg_string(cls, arg_string, additional_config=None):
        """
        arg_string like:
        "model_path=checkpoints_full_model/whole_20.pt,config=data/MobileLLM/config.json"
        """
        args = dict(x.split("=") for x in arg_string.split(",") if x)

        model_path = args.get("model_path")
        config_path = args.get("config")

        # build config
        config = TeacherModel.config_class.from_json_file(config_path)
        config.seq_length = int(args.get("seq_length", 512))
        config.factorization_rank = int(args.get("factorization_rank", 16))
        config.layer_sharing = args.get("layer_sharing", "False").lower() == "true"

        # init model + load weights
        model = StudentModel(config)
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

        # tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "facebook/MobileLLM-350M-layer-share",
            use_fast=False,
            legacy=False,
        )

        return cls(model, tokenizer, device="cuda" if torch.cuda.is_available() else "cpu")

    # --- implement tok_encode / tok_decode / loglikelihood / loglikelihood_rolling / generate_until ---
    def tok_encode(self, string: str):
        return self.tokenizer.encode(string)

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def loglikelihood(self, requests):
        results = []
        for context, continuation in requests:
            inputs = self.tokenizer(context + continuation, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits
            cont_ids = inputs["input_ids"][0, -len(self.tokenizer.encode(continuation)):]
            log_probs = torch.nn.functional.log_softmax(logits[0, -len(cont_ids)-1:-1], dim=-1)
            score = log_probs.gather(1, cont_ids.unsqueeze(-1)).sum().item()
            results.append((score, True))
        return results

    def loglikelihood_rolling(self, requests):
        results = []
        for string in requests:
            tokens = self.tokenizer(string, return_tensors="pt").input_ids[0].to(self.device)
            nll = 0.0
            for i in range(1, len(tokens)):
                inp = tokens[:i].unsqueeze(0)
                target = tokens[i]
                with torch.no_grad():
                    logits = self.model(input_ids=inp).logits
                log_probs = torch.nn.functional.log_softmax(logits[0, -1, :], dim=-1)
                nll += log_probs[target].item()
            results.append(nll)
        return results

    def generate_until(self, requests):
        results = []
        for context, args in requests:
            until = args.get("until", None)
            generated = self.tokenizer(context, return_tensors="pt").input_ids.to(self.device)

            output_text = context
            for _ in range(512):
                with torch.inference_mode():
                    logits = self.model(input_ids=generated).logits
                next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(-1)
                generated = torch.cat([generated, next_token], dim=-1)

                decoded = self.tokenizer.decode(generated[0], skip_special_tokens=True)

                stop_hit = False
                if until:
                    for s in until:
                        if decoded.endswith(s):
                            decoded = decoded[: -len(s)]
                            stop_hit = True
                            break
                if next_token.item() == self.tokenizer.eos_token_id:
                    stop_hit = True

                output_text = decoded
                if stop_hit:
                    break

            results.append(output_text)
        return results
