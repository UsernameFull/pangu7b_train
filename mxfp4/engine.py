"""Full-parameter openPangu training without an FSDP or Transformers dependency."""
from contextlib import nullcontext
import torch
import torch.distributed as dist
from loss import language_loss
from pangu import build_model
from optimizer import ShardedAdamW
from precision import weight_cache


class Engine:
    def __init__(self, path, device, config, batches, accumulation):
        self.cfg = config
        self.device = device
        self.accumulation = accumulation
        self.data = iter(batches)
        self.model = build_model(path,device,config).train()
        print(self.model.load_report,flush=True)
        if self.model.load_report["numel"] != 8030887936:
            raise ValueError("expected the complete openPangu-Embedded-7B checkpoint")
        self.optimizer = ShardedAdamW(self.model,config)

    def step(self, i):
        if self.optimizer.completed+1 != i:
            raise ValueError("nonconsecutive training step")
        self.optimizer.begin()
        total = torch.zeros((),dtype=torch.float32,device=self.device)
        with (weight_cache() if self.cfg.get("cache_weights",False) else nullcontext()):
            for k in range(self.accumulation):
                batch = next(self.data)
                h = self.model(batch["input_ids"])
                loss = language_loss(h,self.model.lm_head.weight,batch["labels"],self.cfg)/self.accumulation
                total.add_(loss.detach())
                self.optimizer.backward(loss,k+1==self.accumulation)
                del loss, h
        self.optimizer.step(self.accumulation)
        dist.all_reduce(total)
        return (total/dist.get_world_size()).item()

    def audit(self):
        info = self.optimizer.audit()
        info["hf_parameters"] = self.model.load_report["hf_parameter_count"]
        return info
