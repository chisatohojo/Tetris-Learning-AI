"""Phase 5.11. Select a bootstrap boundary without changing collection or admission."""
import numpy as np
import torch

from .after_td import TDLearner, WIDTH
from .q_rewards import resume_file

PROBE = np.dtype([("state","u1",WIDTH),("action","u1"),("greedy","u1"),
                  ("chosen_q","<f4"),("best_q","<f4")])


def cut_generator(seed):
    return np.random.default_rng(np.random.SeedSequence([seed,511]))


class CutLearner(TDLearner):
    def __init__(self, config, *args):
        if (config["after_td"]!="B" or config["cut"] not in ("F","G")
                or config["log_interval"]%config["td_lanes"]):
            raise ValueError("Cuts require aligned three-step collection")
        super().__init__(config,*args)
        self.cut_rng = cut_generator(config["seed"])
        self.flags = bytearray()
        self.probes = bytearray()

    def open_journal(self,stack,path,placements):
        self.flag_file = resume_file(stack,path/"cut.bin",placements)
        count = placements//self.config["log_interval"]*self.config["td_lanes"]
        self.probe_file = resume_file(stack,path/"probes.bin",count*PROBE.itemsize)

    def flush_journal(self):
        for f,buf in ((self.flag_file,self.flags),(self.probe_file,self.probes)):
            f.write(buf)
            f.flush()
            buf.clear()

    @torch.no_grad()
    def observe_decisions(self,placements,observations,actions,explore):
        count = len(actions)
        flags = np.asarray(explore,np.uint8)
        if self.config["cut"]=="F":
            self.cuts = flags.astype(bool)
        else:
            eps = [self.epsilon(placements+j) for j in range(count)]
            self.cuts = self.cut_rng.random(count)<eps
        self.flags.extend((flags+2*self.cuts).astype(np.uint8).tobytes())
        if (placements+count)%self.config["log_interval"]:
            return
        sample = np.empty(count,PROBE)
        sample["state"],sample["action"] = observations,actions
        # This separate diagnostic forward pass cannot influence collected IDs.
        q,ids = self.decoder.scores(torch.as_tensor(observations,device=self.device),self.online,self.gamma)
        scores,legal = q.cpu().numpy(),ids.cpu().numpy()
        idx = np.arange(count)
        chosen = ((legal==actions[:,None]) & np.isfinite(scores)).argmax(1)
        sample["greedy"] = legal[idx,scores.argmax(1)]
        sample["chosen_q"] = scores[idx,chosen]
        sample["best_q"] = scores.max(1)
        if not np.array_equal(legal[idx,chosen],actions) or not np.isfinite(sample["chosen_q"]).all():
            raise ValueError("Missing selected representative")
        self.probes.extend(sample.tobytes())
