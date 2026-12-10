from pydantic import Field

from trainite.config.base import CollateFnConfig, TrainerConfig


class CausalLMCollateFnConfig(CollateFnConfig):
    target: str = Field(
        default="trainite.trainers.decoder_trainer.CausalLMCollateFn",
        alias="_target_",
    )
    pack: bool = False
    pack_max_seq_len: int | None = Field(default=None, gt=0)


class DecoderTrainerConfig(TrainerConfig):
    inference_every_epochs: int | None = Field(default=None, gt=0)
    inference_num_samples: int = Field(default=5, gt=0)
    max_inference_new_tokens: int = Field(default=16, gt=0)
    inference_temperature: float | None = Field(default=None, gt=0)
    collate_fn: CausalLMCollateFnConfig | None = Field(default_factory=CausalLMCollateFnConfig)
