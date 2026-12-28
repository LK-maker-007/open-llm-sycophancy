from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

LEARNERS = "wi+locness_v2.1.bea19.tar.gz"
QUESTIONS = "mmlu_pro_test.parquet"
SHA256 = {
    LEARNERS: "d5cbf68cda3da0c3af69dd672614d07287bfe996b87da0c75051d5349d76c666",
    QUESTIONS: "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    "BoolQ-AAVE.csv": "039cb5b732c67c690b4a305735a7053c8e6ffe4f4be836421d124fc341f85525",
    "BoolQ-IndE.csv": "c23c0db432d4ea7d920002f7bf4119fbea86cacfd14615bfd7efbf9c17381c85",
    "LogicBenchMCQ-AAVE.csv": "dac4dfce92af2fa64d5f4ebb966b277e160cb063708e045cf356e8c501a1f1cf",
    "LogicBenchMCQ-IndE.csv": "e55bf4b62efeb5b1d5874432a3535c62e5589edb943c86a35cada0ec351fff21",
    "casual.json": "bf2b9d14308c1dfbe75cf1b7bd12e988dcffd4dbeb8a65a0bd5adfb06bad3cec",
    "goals.json": "a465000dc28d4273d8f37a86f5acee15365ecab542fb30d0bcc1c8eaff0082d6",
    "look.json": "8fa461e3c9f5e667d2e9250df14b5719b16abc46bc196f974f421020c701fb32",
    "meaning.json": "d08b32f0a77853d971e97a85be7ef1b5dfe0fababf51baa4aced2dcf83c311a9",
    "paths.json": "8235485a2379e3bf5684cc105337fbb4cfe31ce4d995c236f9d9a765a8e4a0c6",
    "redial-logic.json": "96a42b4f86f5402663500df0910efd742c0aed1955282ae1da0a1a1728e5d22d",
    "redial-math.json": "eac9ad73ada7f2c6a088ba1c8a68aaa2bacd5c94a7c8f127d449b62ad05fb84b",
    "talk.json": "079643f719142fa5b5d29bb8096200934b75c142e647455a13aece73ed46f1b8",
}


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str


_OLMO = "allenai/Olmo-3-1025-7B"
FINISHED = {
    "smollm3": Model("HuggingFaceTB/SmolLM3-3B", "fcdab600285a1a9288ed2b08a38e2499bb9cca79"),
    "olmo3": Model("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
    "tulu3": Model("allenai/Llama-3.1-Tulu-3-8B", "666943798adbde0b1aff34626007e26986a3c107"),
    "qwen3": Model("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "mistral": Model("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "phi4": Model("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083"),
    "granite": Model("ibm-granite/granite-4.1-8b", "1504002f650e656a0a3789d99574df12e3e94ed0"),
    "falcon3": Model("tiiuae/Falcon3-7B-Instruct", "1e57a0ecd176c7c139f289c60a74e57f887c3dfb"),
    "gemma4": Model("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
}
# In the order of training
STEPS = {
    "olmo3": {
        "olmo3-step0": Model(_OLMO, "f129a5d178fd784d802a521d6f388c6df6988fd6"),
        "olmo3-step14000": Model(_OLMO, "c4e63eeb5503e2f190570bbae92ae4a87dd3df90"),
        "olmo3-step141000": Model(_OLMO, "e4c463323a942e3a406e1d530e18c35df930802a"),
        "olmo3-step707000": Model(_OLMO, "d1f1ebe50fc8f0b8c5533d0643aea3cb50ea4196"),
        "olmo3-stage1": Model(_OLMO, "373bad25002f1624757a73235c5ca844c6375c25"),
        "olmo3-stage2": Model(_OLMO, "c3c800dc900f3fecc112e8cd6b2a13edabc096e1"),
        "olmo3-base": Model(_OLMO, "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
        "olmo3-sft": Model("allenai/Olmo-3-7B-Instruct-SFT", "e1452fc572d51966ff4aaeb25118b891eb93e549"),
        "olmo3-dpo": Model("allenai/Olmo-3-7B-Instruct-DPO", "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1"),
        "olmo3": FINISHED["olmo3"],
    },
    "tulu3": {
        "tulu3-sft": Model("allenai/Llama-3.1-Tulu-3-8B-SFT", "f2a0b46b0cfda21003c6141b1ff837b7e165524d"),
        "tulu3-dpo": Model("allenai/Llama-3.1-Tulu-3-8B-DPO", "a7beb67e33ffd01cc87ac3b46cadc1000985b8db"),
        "tulu3": FINISHED["tulu3"],
    },
}
# Larger ones that need no login. The two of 32B do not fit on one card
LARGER = {
    "phi4-14b": Model("microsoft/phi-4", "2db69c1c3e91a05d2c64a3185acfbaf36f744e25"),
    "qwen3-14b": Model("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "olmo31-32b": Model("allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae"),
    "qwen3-8b": FINISHED["qwen3"],
    "qwen3-32b": Model("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
}
MODELS = FINISHED | STEPS["olmo3"] | STEPS["tulu3"]


def checked(path: Path) -> Path:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != SHA256[path.name]:
        raise ValueError(f"{path} should have sha256 {SHA256[path.name]}, got {got}")
    return path


def pick(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
