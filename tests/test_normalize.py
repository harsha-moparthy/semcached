"""Exact-tier key behaviour: byte-noise-insensitive, meaning-sensitive."""
from semcached.normalize import canonical_request, exact_key, partition_key


def req(**over):
    base = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is entropy?"},
        ],
    }
    base.update(over)
    return base


def test_whitespace_and_unicode_noise_same_key():
    a = req(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What  is \u00a0 entropy?"},  # nbsp + runs
    ])
    assert exact_key("t", "v1", a) == exact_key("t", "v1", req())


def test_stream_flag_and_unknown_fields_ignored():
    a = req(stream=True, user="abc123")
    assert exact_key("t", "v1", a) == exact_key("t", "v1", req())


def test_temperature_float_noise_same_key():
    # sub-1e-4 float noise is conflated by design (rounded to 4 decimals) ...
    assert exact_key("t", "v1", req(temperature=0.70000001)) == exact_key(
        "t", "v1", req(temperature=0.7))
    # ... but a real setting change is not
    assert exact_key("t", "v1", req(temperature=0.2)) != exact_key("t", "v1", req())


def test_case_is_preserved():
    # deliberately NOT conflated at the exact tier
    a = req(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "what is entropy?"},
    ])
    assert exact_key("t", "v1", a) != exact_key("t", "v1", req())


def test_model_and_params_change_key():
    assert exact_key("t", "v1", req(model="gpt-4o")) != exact_key("t", "v1", req())
    assert exact_key("t", "v1", req(max_tokens=100)) != exact_key("t", "v1", req())


def test_tenant_and_version_change_both_keys():
    assert exact_key("a", "v1", req()) != exact_key("b", "v1", req())
    assert partition_key("a", "v1", req()) != partition_key("b", "v1", req())
    assert partition_key("a", "v1", req()) != partition_key("a", "v2", req())


def test_partition_ignores_final_user_message_only():
    a = req()
    b = req(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Completely different question"},
    ])
    assert partition_key("t", "v1", a) == partition_key("t", "v1", b)
    c = req(messages=[
        {"role": "system", "content": "DIFFERENT SYSTEM"},
        {"role": "user", "content": "What is entropy?"},
    ])
    assert partition_key("t", "v1", a) != partition_key("t", "v1", c)


def test_canonical_request_drops_none():
    assert "temperature" not in canonical_request(req(temperature=None))
