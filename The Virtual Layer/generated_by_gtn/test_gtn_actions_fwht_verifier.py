from generated_by_gtn.gtn_actions_fwht_verifier import fwht8_int, verify_parseval_and_involution

def test_gtn_generated_fwht8_parseval_and_involution() -> None:
    res = verify_parseval_and_involution([3, -7, 11, 0, -5, 13, 2, -1])
    assert res["parseval_exact"] is True
    assert res["involution_exact"] is True
    assert len(fwht8_int([1, 0, 0, 0, 0, 0, 0, 0])) == 8
