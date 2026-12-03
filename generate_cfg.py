import hydra
import pandas as pd
import torch

from protgen.data import ProteinDataset


@hydra.main(config_path="config", config_name="classifier-free-guidance", version_base=None)
def main(cfg):
    torch.manual_seed(cfg.seed)

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    dataset = ProteinDataset("data/train.csv")
    target = dataset.fam_to_idx[cfg.guidance.family]
    weight = cfg.guidance.guidance_weight

    model = hydra.utils.instantiate(
        cfg.model.init,
        vocab_size=dataset.vocab_size,
        max_length=dataset.max_length,
    ).to(device)

    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device))
    model.eval()

    sequences = []
    remaining = cfg.num_samples
    while remaining > 0:
        n = min(cfg.guidance.chunk_size, remaining)
        tokens = model.generate_cfg(n, temperature=cfg.temperature, y=target, guidance_weight_w= weight)
        sequences += [dataset.decode(row) for row in tokens]
        remaining -= n
        print(f"{len(sequences)} / {cfg.num_samples} sequences")

    pd.DataFrame({"sequence": sequences}).to_csv(cfg.samples_path, index=False)

if __name__ == "__main__":
    main()


