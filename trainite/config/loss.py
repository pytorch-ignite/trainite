from trainite.config.base import LossConfig
from pydantic import Field


class CausalLMLoss(LossConfig):
    target: str = Field(
        default="trainite.trainers.decoder_trainer.CausalLMCrossEntropyLoss",
        alias="_target_",
    )


class Gemma4MoELoss(LossConfig):
    target: str = Field(
        default="trainite.models.gemma4_moe.GemmaMoECausalLMLoss",
        alias="_target_",
    )
    aux_loss_coef: float = 0.01
