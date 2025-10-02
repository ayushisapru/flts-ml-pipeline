import yaml
from pathlib import Path

def load_config(model_config_path: str):
    cfg = yaml.safe_load(open(model_config_path))
    if "inherit" in cfg:
        base = yaml.safe_load(open(Path("config") / f"{cfg['inherit']}.yaml"))
        base.update(cfg)
        cfg = base
        cfg.pop("inherit", None) 
    return cfg
