# analysis/cloud/tests/test_stm_driver_partition.py  (new; mirror the dir of other cloud tests)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # analysis/cloud on path

from stm_bigquery_cloud import build_topic_block_partition


def test_build_partition_from_cli():
    p = build_topic_block_partition(
        group_var="source_cohort", background_k=30,
        foreground_arg="cancer:10,dementia:10", K=50)
    assert p.K == 50
    assert p.groups == ("cancer", "dementia")


def test_build_partition_none_when_unset():
    assert build_topic_block_partition(
        group_var="source_cohort", background_k=None,
        foreground_arg=None, K=40) is None


def test_build_partition_k_mismatch_raises():
    import pytest
    with pytest.raises(ValueError, match="K"):
        build_topic_block_partition(
            group_var="source_cohort", background_k=30,
            foreground_arg="cancer:10", K=50)  # 30+10 != 50


_REQUIRED_ARGS = [
    "--cdr", "p.d", "--billing", "b",
    "--covariate-formula", "~ sex",
    "--categorical-cols", "sex",
    "--continuous-cols", "age",
    "--out-dir", "/tmp/out",
]


def test_parse_args_hardening_flags_default_on():
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS)
    assert args.reference_topic is True
    assert args.spectral_init is True


def test_parse_args_hardening_flags_set():
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS + [
        "--reference-topic",
        "--spectral-init",
    ])
    assert args.reference_topic is True
    assert args.spectral_init is True


def test_parse_args_hardening_flags_disabled():
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS + [
        "--no-reference-topic",
        "--no-spectral-init",
    ])
    assert args.reference_topic is False
    assert args.spectral_init is False


def test_parse_args_spectral_method_defaults():
    """spectral_method defaults to 'auto' (ADR 0037); spectral_d and
    spectral_min_doc_freq default to None and 5 respectively."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS)
    assert args.spectral_method == "auto"
    assert args.spectral_d is None
    assert args.spectral_min_doc_freq == 5


def test_parse_args_spectral_method_scalable_flags():
    """--spectral-method scalable --spectral-d 256 --spectral-min-doc-freq 3 parse
    and are forwarded to args as expected."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS + [
        "--spectral-method", "scalable",
        "--spectral-d", "256",
        "--spectral-min-doc-freq", "3",
    ])
    assert args.spectral_method == "scalable"
    assert args.spectral_d == 256
    assert args.spectral_min_doc_freq == 3


def test_parse_args_full_sigma_knobs_defaults():
    """min_pair_support defaults to 1 (the pd_complete observed/free threshold)."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS)
    assert args.min_pair_support == 1


def test_parse_args_full_sigma_knobs_set():
    """--min-pair-support 20 parses and forwards correctly."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS + [
        "--min-pair-support", "20",
    ])
    assert args.min_pair_support == 20


def test_parse_args_sigma_diagonal_pin_default():
    """sigma_diagonal_pin defaults to 1.0 (standard unit-diagonal pin)."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS)
    assert args.sigma_diagonal_pin == 1.0


def test_parse_args_sigma_diagonal_pin_set():
    """--sigma-diagonal-pin 5.0 parses and forwards correctly (calibrated
    generative scale c*, ADR 0036)."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS + [
        "--sigma-diagonal-pin", "5.0",
    ])
    assert args.sigma_diagonal_pin == 5.0


def test_parse_args_sigma_model_defaults_to_unset():
    """--estimate-sigma-diagonal and --sigma-init default to None, which
    OnlineSTMEstimator drops, so spark-vi picks the Sigma model (a free covariance)
    and its start; explicit values still parse."""
    from stm_bigquery_cloud import parse_args
    args = parse_args(_REQUIRED_ARGS)
    assert args.estimate_sigma_diagonal is None
    assert args.sigma_init is None
    args = parse_args(_REQUIRED_ARGS + ["--no-estimate-sigma-diagonal", "--sigma-init", "1"])
    assert args.estimate_sigma_diagonal is False
    assert args.sigma_init == 1.0
