"""One trainer selection shared by the existing SFT server and torchrun worker."""


def build_online_trainer(cfg):
    name = str(cfg.get("online_trainer", "sft"))
    if name == "sft":
        from src.trainer.SFTTrainer import SFTTrainer
        return SFTTrainer(cfg)
    if name == "action_awr":
        from src.trainer.ActionExpertAWRTrainer import ActionExpertAWRTrainer
        return ActionExpertAWRTrainer(cfg)
    raise ValueError(f"Unknown online_trainer: {name!r}")
