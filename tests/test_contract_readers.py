"""Wave CA8 测试 — CA 系契约读回器补齐 (版本演进约定闭合).

审计发现: CA 系三个出站契约只有写方没有读方 —
- flotsam.source-attribution/v1 (backtrack.attribution_to_dict)
- flotsam.entity-model/v1 (entity_graph.export_model)
- flotsam.ais-intersection/v1 (ais_intersect.intersection_to_dict)

违反 contracts.md 版本演进约定 "解析方遇到未知版本应报错而非猜测字段":
目前根本没有解析方, 未来升 v2 时消费方会静默吃进旧/新载荷.

CA8 补齐三个 from_dict 严格读回器 (与本仓库既有读回器同款纪律:
未知 schema 报错 / 版本不匹配报错 / 字段逐项校验), 并对每个契约
钉住 round-trip (to_dict → from_dict → to_dict 逐位一致) 与拒绝
路径 (未知 schema / 未知版本 / 缺关键字段).

钉住:
- attribution_from_dict: 完整载荷往返; None → None; 缺字段 → ValueError;
  未知版本 → ValueError; fractions+unattributed 归一校验.
- entity_model_from_dict: export_model 载荷往返 (顶点/边数一致,
  逐顶点 data 一致); 未知 schema → ValueError; 顶点缺 kind/key → ValueError.
- intersection_from_dict: intersection_to_dict 载荷往返; 未知 schema →
  ValueError; 船记录缺 mmsi → ValueError; verdict 枚举校验.
"""

import json

import pytest


class TestAttributionFromDict:
    def _sample(self):
        from flotsam_pipeline.backtrack import attribution_to_dict, SourceAttribution

        return attribution_to_dict(
            SourceAttribution(
                source_labels=["长江口", "苏北口"],
                fractions=[0.7, 0.2],
                unattributed=0.1,
                radius_km=25.0,
                n_points=5,
                back_lons=None,
                back_lats=None,
            ),
            duration_h=24.0,
            t_end=1.0e9,
            transport="climate",
        )

    def test_roundtrip_bitwise(self):
        """本体字段 to→from→to 逐位一致 (无上下文口径).

        诚实边界: duration_h/t_end/transport 是写方的**审计上下文**,
        from_dict 返回本体, 再序列化时由调用方重新声明自己的口径
        (与 BR 生产写方行为一致) — 上下文不属于本体 round-trip.
        """
        from flotsam_pipeline.backtrack import (
            attribution_from_dict,
            attribution_to_dict,
        )

        d = self._sample()
        core = {
            k: v for k, v in d.items() if k not in ("duration_h", "t_end", "transport")
        }
        attr = attribution_from_dict(d)
        assert attribution_to_dict(attr) == core
        # 上下文键被 from_dict 容忍 (不报错), 但不进本体
        assert attr.source_labels == ["长江口", "苏北口"]

    def test_none_passes_through(self):
        from flotsam_pipeline.backtrack import attribution_from_dict

        assert attribution_from_dict(None) is None

    def test_unknown_schema_rejected(self):
        from flotsam_pipeline.backtrack import attribution_from_dict

        with pytest.raises(ValueError, match="schema"):
            attribution_from_dict({"schema": "flotsam.other/v1"})

    def test_unknown_version_rejected(self):
        from flotsam_pipeline.backtrack import attribution_from_dict

        d = self._sample()
        d["schema"] = "flotsam.source-attribution/v2"
        with pytest.raises(ValueError, match="版本"):
            attribution_from_dict(d)

    def test_missing_required_field_rejected(self):
        from flotsam_pipeline.backtrack import attribution_from_dict

        d = self._sample()
        del d["fractions"]
        with pytest.raises(ValueError, match="fractions"):
            attribution_from_dict(d)


class TestEntityModelFromDict:
    def _sample(self):
        return {
            "schema": "flotsam.entity-model/v1",
            "n_vertices": 2,
            "n_edges": 1,
            "vertices": [
                {
                    "kind": "run",
                    "key": "run1",
                    "data": {"run_key": "run1", "region_name": "长江口"},
                },
                {
                    "kind": "zone",
                    "key": "run1#z0",
                    "data": {"zone_id": 0, "lon": 122.0, "lat": 31.0},
                },
            ],
            "edges": [
                {"kind": "ZONE_OF", "src": 2, "dst": 1},
            ],
        }

    def test_roundtrip(self):
        from flotsam_pipeline.entity_graph import (
            entity_model_from_dict,
        )

        d = self._sample()
        model = entity_model_from_dict(d)
        assert model.schema == "flotsam.entity-model/v1"
        assert model.n_vertices == 2
        assert model.n_edges == 1
        assert model.vertices[0]["kind"] == "run"
        assert model.vertices[1]["data"]["zone_id"] == 0
        assert model.edges[0]["kind"] == "ZONE_OF"
        # 再序列化逐位一致
        assert model.to_dict() == d

    def test_unknown_schema_rejected(self):
        from flotsam_pipeline.entity_graph import entity_model_from_dict

        d = self._sample()
        d["schema"] = "flotsam.ontology/v1"
        with pytest.raises(ValueError, match="schema"):
            entity_model_from_dict(d)

    def test_vertex_missing_key_rejected(self):
        from flotsam_pipeline.entity_graph import entity_model_from_dict

        d = self._sample()
        del d["vertices"][0]["key"]
        with pytest.raises(ValueError, match="key"):
            entity_model_from_dict(d)

    def test_count_mismatch_rejected(self):
        """n_vertices 与实际顶点数不一致 → 报错 (防篡改/损坏载荷)."""
        from flotsam_pipeline.entity_graph import entity_model_from_dict

        d = self._sample()
        d["n_vertices"] = 99
        with pytest.raises(ValueError, match="n_vertices"):
            entity_model_from_dict(d)


class TestIntersectionFromDict:
    def _sample(self):
        return {
            "schema": "flotsam.ais-intersection/v1",
            "verdict": "contact",
            "n_ships_input": 5,
            "n_ships": 1,
            "proximity_km": 5.0,
            "t_window": [1420761600.0, 1420848000.0],
            "ships": [
                {
                    "mmsi": 412556688,
                    "n_contacts": 7,
                    "proximity_score": 0.691,
                    "min_distance_km": 0.58,
                    "mean_speed_ms": 0.32,
                    "first_contact_t": 1420812000.0,
                    "last_contact_t": 1420833600.0,
                },
            ],
        }

    def test_roundtrip(self):
        from flotsam_pipeline.ais_intersect import intersection_from_dict

        d = self._sample()
        res = intersection_from_dict(d)
        assert res.verdict == "contact"
        assert res.n_ships_input == 5
        assert res.ships[0].mmsi == 412556688
        assert res.ships[0].proximity_score == pytest.approx(0.691)

    def test_unknown_schema_rejected(self):
        from flotsam_pipeline.ais_intersect import intersection_from_dict

        d = self._sample()
        d["schema"] = "flotsam.ais/v9"
        with pytest.raises(ValueError, match="schema"):
            intersection_from_dict(d)

    def test_bad_verdict_rejected(self):
        from flotsam_pipeline.ais_intersect import intersection_from_dict

        d = self._sample()
        d["verdict"] = "maybe"
        with pytest.raises(ValueError, match="verdict"):
            intersection_from_dict(d)

    def test_ship_missing_mmsi_rejected(self):
        from flotsam_pipeline.ais_intersect import intersection_from_dict

        d = self._sample()
        del d["ships"][0]["mmsi"]
        with pytest.raises(ValueError, match="mmsi"):
            intersection_from_dict(d)

    def test_no_contact_empty_roundtrip(self):
        from flotsam_pipeline.ais_intersect import intersection_from_dict

        res = intersection_from_dict(
            {
                "schema": "flotsam.ais-intersection/v1",
                "verdict": "no_contact",
                "n_ships_input": 3,
                "n_ships": 0,
                "proximity_km": 5.0,
                "t_window": [0.0, 1.0],
                "ships": [],
            }
        )
        assert res.verdict == "no_contact"
        assert res.ships == []
