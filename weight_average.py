"""
The averaged network: a second copy of jimbo that follows the trained one slowly (step 2, docs/next_steps_v2.md).

Why: a single saved network is a lottery ticket. In run 20261223_190131_linux the one of sweep 4 finished stage 2 in 61%
of its greedy games, the stream of newest weights at the same time in 96%. The best and the second best action are often
almost equal in Q-learning, so tiny weight changes flip the choice (policy churn, Schaul et al. 2022). A network that stays
the same all game can sit in a habit the next one would walk out of: that one mined coal forever, the one of sweep 5 stood
still on map 48. Averaged with each other (no training, 28 games against 28) they finished stage 2 within 1000 steps in 26
games, on their own in 12.

What it is: after every gradient step the copy moves a bit towards the trained network,
    average += (network - average) / (share * updates so far)
which makes it a mean over roughly the last `share` of the training. The length grows with the training (as in Karras et
al. 2024, arXiv 2312.02696): early on he learns fast and old networks only hold him back, later the average can reach back
further. On average the weights in it are ~9% of the training old at share 0.1, so ~1.4M steps at 15M steps. The two
networks in the test above were 3M steps apart. In a small walking world (one run) 0.1 did a bit better than the newest
network once he had the basics, 0.03 jumped around as much as the newest one and 0.3 lagged behind.

What it is NOT: part of the training. The target network, the actors' training games and the gradients never see it, so a run
learns exactly the same with and without it. It only plays its share of the greedy evals and is what gets saved
(Config.AVERAGE_WEIGHTS, 0 = off).
"""
import copy

import torch


class WeightAverage:
    def __init__(self, net, share):
        """net: the trained network (on the learner's device), share: Config.AVERAGE_WEIGHTS, above 0 up to 1"""
        if not 0 < share <= 1:
            raise ValueError(f"AVERAGE_WEIGHTS has to be between 0 (off) and 1, not {share}")
        self.share = float(share)
        self.updates = 0  # gradient steps it has seen
        self.net = copy.deepcopy(net).eval()
        self.net.requires_grad_(False)

    @torch.no_grad()
    def update(self, net):
        """Once after every gradient step. The first ones are plain copies: nothing to average yet."""
        self.updates += 1
        step = min(1.0, 1.0 / (self.share * self.updates))
        torch._foreach_lerp_(list(self.net.parameters()), [p.detach() for p in net.parameters()], step)

    @torch.no_grad()
    def distance(self, net):
        """How far the trained network is from its average, relative to its size (learner.csv, 0 = the same)."""
        diff = torch.stack([(p - q).pow(2).sum() for p, q in zip(net.parameters(), self.net.parameters())]).sum()
        size = torch.stack([p.pow(2).sum() for p in net.parameters()]).sum()
        return float((diff / size.clamp(min=1e-12)).sqrt())

    # ---- autosave (checkpoints.py)
    def state_dict(self):
        return {"net": self.net.state_dict(), "updates": self.updates}

    def load_state_dict(self, saved, net, updates):
        """
        saved: state_dict() of an autosave. None (an autosave from before): it starts over at `net`, the resumed network,
        as if it had been there for all of the `updates` so far, so it moves on slowly from there.
        """
        self.net.load_state_dict(net.state_dict() if saved is None else saved["net"])
        self.updates = int(updates if saved is None else saved["updates"])
