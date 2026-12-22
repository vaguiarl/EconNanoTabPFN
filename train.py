"""Matched compute. Train using fresh synthetic tables, no real data access."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import torch
from model import ARMS, Nano, sample

SEEDS = (42, 314, 2718)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def train(arm, seed, steps, device, out):
    torch.manual_seed(seed)
    network = Nano().to(device)
    init = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in network.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    g = torch.Generator().manual_seed(seed + 10000)
    lengths = torch.randint(10, 48, (steps,), generator=torch.Generator().manual_seed(seed + 20000)).tolist()
    trace = []
    tic = time.perf_counter()
    for step, n in enumerate(lengths, 1):
        x, y = sample(arm, 32, 50, g)
        x, y = x.to(device), y.to(device)
        scores = network(x[:, :n], y[:, :n], x[:, n:])
        loss = torch.nn.functional.cross_entropy(scores.flatten(0,1), y[:, n:].long().flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % max(1, steps//10) == 0 or step == steps:
            value = loss.item()
            if not (0 <= value < float('inf')):
                raise ValueError("Non-finite loss")
            trace.append(dict(step=step, loss=value))
            if step==steps or step%250==0:
                print(f"{arm} {seed} {step}/{steps} loss={value:.3f} {time.perf_counter()-tic:.1f}s", flush=True)
    seconds = time.perf_counter()-tic
    name = out/f"{arm}-{seed}"
    torch.save(network.cpu().state_dict(), name.with_suffix('.pt'))
    info = dict(arm=arm, seed=seed, steps=steps, seconds=seconds, device=device, threads=torch.get_num_threads(),
                num_params=sum(p.numel() for p in network.parameters()), batch=32, rows=50, trace=trace,
                machine=platform.machine(), torch=str(torch.__version__), init_sha256=init,
                split_sha256=hashlib.sha256(bytes(lengths)).hexdigest(), model_sha256=digest('model.py'),
                train_sha256=digest('train.py'), weights_sha256=digest(name.with_suffix('.pt')))
    name.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=750)
    p.add_argument('--device', default='cpu', choices=['cpu','mps','cuda'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--arms', choices=ARMS, nargs='+', default=ARMS)
    p.add_argument('--out', type=Path, default=Path('weights'))
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True,parents=True)
    for seed in a.seeds:
        for arm in a.arms:
            train(arm, seed, a.steps, a.device, a.out)
