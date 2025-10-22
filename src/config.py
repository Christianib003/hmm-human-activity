from dataclasses import dataclass

@dataclass(frozen=True)
class DataCfg:
    sampling_hz: int = 50 
    session_a_dir: str = "data/session_A"
    session_b_dir: str = "data/session_B"
    combined_cols: tuple = ("timestamp","ax","ay","az","gx","gy","gz","activity","session_id")


@dataclass(frozen=True)
class WindowCfg:
    seconds: float = 2.0 
    overlap: float = 0.5 
    label_strategy: str = "majority"


@dataclass(frozen=True)
class FeatureCfg:
    use_magnitude: bool = True
    use_frequency: bool = True
    freq_bins: int = 128 
    include_correlations: bool = True


@dataclass(frozen=True)
class HMMSpec:
    states: tuple = ("standing","walking","jumping","still")
    covariance_type: str = "diag" 
    use_em: bool = True  
    em_max_iter: int = 15
    random_seed: int = 42


CFG = dict(data=DataCfg(), window=WindowCfg(), feats=FeatureCfg(), hmm=HMMSpec())
