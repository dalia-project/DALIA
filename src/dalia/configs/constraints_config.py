# Copyright 2024-2025 DALIA authors. All rights reserved.

import tomllib
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from dalia.__init__ import NDArray, xp


class ConstraintConfig(BaseModel, ABC):
    """Linear constraint c x = e, declared on a submodel (acting on its block of
    the latent field) or on the model (acting on the whole latent field)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["sum_to_zero", "linear"] = None

    @abstractmethod
    def build(self, n: int) -> tuple[NDArray, NDArray]:
        """Constraint rows c of shape (k, n) and right-hand side e of shape (k,)."""
        ...


class SumToZeroConstraintConfig(ConstraintConfig):
    """The n entries sum to zero."""

    def build(self, n: int) -> tuple[NDArray, NDArray]:
        return xp.ones((1, n), dtype=xp.float64), xp.zeros(1, dtype=xp.float64)


class LinearConstraintConfig(ConstraintConfig):
    """General constraint c x = e, e defaults to zero. c and e are given inline, or
    loaded from input_file, a NumPy .npz archive (np.savez) with an array "c" and
    optionally an array "e"."""

    c: list[list[float]] = None
    e: list[float] = None
    input_file: str = None

    @model_validator(mode="after")
    def check_shapes(self):
        if self.input_file is not None:
            if self.c is not None or self.e is not None:
                raise ValueError("Give c and e either inline or through input_file, not both.")
            return self

        if not self.c:
            raise ValueError("c must have at least one row, or give input_file.")
        if len({len(row) for row in self.c}) != 1:
            raise ValueError("All rows of c must have the same length.")
        if self.e is not None and len(self.e) != len(self.c):
            raise ValueError(
                f"e must have one entry per row of c ({len(self.c)} rows), got {len(self.e)}."
            )
        return self

    def build(self, n: int) -> tuple[NDArray, NDArray]:
        c = self.c
        e = self.e
        if self.input_file is not None:
            data = np.load(self.input_file)
            if "c" not in data.files:
                raise ValueError(f"{self.input_file} has no array 'c'.")
            c = np.atleast_2d(data["c"])
            if "e" in data.files:
                e = data["e"].reshape(-1)
                if e.shape[0] != c.shape[0]:
                    raise ValueError(
                        f"e must have one entry per row of c ({c.shape[0]} rows), got {e.shape[0]}."
                    )

        c = xp.asarray(c, dtype=xp.float64)
        if c.shape[1] != n:
            raise ValueError(f"c must have {n} columns, got {c.shape[1]}.")

        if e is None:
            e = xp.zeros(c.shape[0], dtype=xp.float64)
        else:
            e = xp.asarray(e, dtype=xp.float64)

        return c, e


def parse_config(config: dict | str) -> ConstraintConfig:
    if isinstance(config, str):
        with open(config, "rb") as f:
            config = tomllib.load(f)

    constraint_type = config.get("type")
    if constraint_type == "sum_to_zero":
        return SumToZeroConstraintConfig(**config)
    if constraint_type == "linear":
        return LinearConstraintConfig(**config)
    raise ValueError(f"Unknown constraint type: {constraint_type}")
