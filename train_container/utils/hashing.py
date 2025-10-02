import hashlib
import json

def get_config_hash(cfg: dict) -> str:
    cfg_str = json.dumps(cfg, sort_keys=True)
    return hashlib.md5(cfg_str.encode()).hexdigest()