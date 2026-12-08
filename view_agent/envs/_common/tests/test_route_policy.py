"""URL routing of the render client: least in-flight (default) and scene hashing."""
import view_agent.envs._common.service.async_client_routed as routed
from view_agent.envs._common.service.async_client_routed import HRWRoutedAsyncUnifiedClient


def _client(urls="http://a;http://b;http://c", **kw):
    return HRWRoutedAsyncUnifiedClient(urls, **kw)


def test_default_policy_is_least_inflight_with_round_robin_ties():
    c = _client()
    assert c.route_policy == "least_inflight"
    routed._INFLIGHT.update({"http://a": 0, "http://b": 0, "http://c": 0})
    firsts = {c._rank_urls_by_load()[0] for _ in range(6)}
    assert firsts == {0, 1, 2}          # idle URLs are all used, not just the first


def test_loaded_urls_sort_last():
    c = _client()
    routed._INFLIGHT.update({"http://a": 5, "http://b": 0, "http://c": 2})
    assert c._rank_urls_by_load() == [1, 2, 0]


def test_counters_are_shared_across_client_objects():
    c1, c2 = _client(), _client()
    routed._INFLIGHT.update({"http://a": 3, "http://b": 0, "http://c": 3})
    assert c1._rank_urls_by_load()[0] == 1 and c2._rank_urls_by_load()[0] == 1


def test_scene_hash_is_deterministic_and_legacy_flag_selects_it():
    c = _client(route_by_scene=True)
    assert c.route_policy == "scene_hash"
    assert c._rank_urls_hrw("scene0011_00") == _client(route_policy="scene_hash")._rank_urls_hrw("scene0011_00")


def test_single_url_needs_no_policy():
    c = _client("http://only")
    assert c._rank_urls_by_load() == [0]
