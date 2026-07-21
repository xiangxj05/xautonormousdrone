"""Tests for owner recognition and command interpretation."""

from __future__ import annotations

import pathlib

import pytest

from src.xautonomousdrone.owner.recognition import (
    CommandInterpreter,
    OwnerRecognizer,
)
from src.xautonomousdrone.types import (
    InstructionKind,
    OwnerProfile,
    Position,
    RecognitionSource,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _alice() -> OwnerProfile:
    return OwnerProfile(
        name="Alice",
        id="aa:bb:cc:dd:ee:ff",
        anchor_position=Position(37.4219, -122.0840, 50.0),
        trust_level=100.0,
    )


def _bob() -> OwnerProfile:
    return OwnerProfile(
        name="Bob",
        id="11:22:33:44:55:66",
        anchor_position=Position(37.4225, -122.0850, 30.0),
        trust_level=50.0,
    )


def _yuwenzhu() -> OwnerProfile:
    return OwnerProfile(
        name="俞文竹",
        id="aa:bb:cc:dd:ee:f0",
        anchor_position=Position(37.4219, -122.0840, 50.0),
        trust_level=100.0,
    )


def _yu_wenzhu() -> OwnerProfile:
    return OwnerProfile(
        name="俞文竹",
        id="77:88:99:aa:bb:cc",
        anchor_position=Position(37.4221, -122.0835, 40.0),
        trust_level=85.0,
    )


# ---------------------------------------------------------------------------
# OwnerRecognizer
# ---------------------------------------------------------------------------

class TestOwnerRecognizer:
    """Tests for identity recognition."""

    def test_no_owners_returns_none(self) -> None:
        rec = OwnerRecognizer()
        assert rec.recognize(RecognitionSource.GPS_PROXIMITY, current_drone_position=Position(37.4219, -122.0840, 50)) is None

    def test_ble_beacon_match(self) -> None:
        rec = OwnerRecognizer([_alice()])
        profile = rec.recognize(RecognitionSource.BLE_BEACON, ble_mac_address="AA:BB:CC:DD:EE:FF")
        assert profile is not None
        assert profile.name == "Alice"

    def test_ble_beacon_no_match(self) -> None:
        rec = OwnerRecognizer([_alice()])
        assert rec.recognize(RecognitionSource.BLE_BEACON, ble_mac_address="00:11:22:33:44:55") is None

    def test_ble_beacon_yuwenzhu(self) -> None:
        """Confirm 俞文竹 can be recognized via BLE beacon."""
        rec = OwnerRecognizer([_yuwenzhu()])
        profile = rec.recognize(RecognitionSource.BLE_BEACON, ble_mac_address="AA:BB:CC:DD:EE:F0")
        assert profile is not None
        assert profile.name == "俞文竹"

    def test_gps_proximity_yuwenzhu(self) -> None:
        """Confirm 俞文竹 can be recognized via GPS proximity."""
        rec = OwnerRecognizer([_yuwenzhu()])
        drone_near = Position(37.421901, -122.08401, 50.0)
        profile = rec.recognize(RecognitionSource.GPS_PROXIMITY, current_drone_position=drone_near)
        assert profile is not None
        assert profile.name == "俞文竹"

    def test_gps_proximity_match(self) -> None:
        rec = OwnerRecognizer([_alice()])
        drone_near = Position(37.421901, -122.08401, 50.0)
        profile = rec.recognize(RecognitionSource.GPS_PROXIMITY, current_drone_position=drone_near)
        assert profile is not None
        assert profile.name == "Alice"

    def test_gps_proximity_no_match_outside_range(self) -> None:
        rec = OwnerRecognizer([_alice()])
        drone_far = Position(37.400, -122.06, 50.0)
        assert rec.recognize(RecognitionSource.GPS_PROXIMITY, current_drone_position=drone_far) is None

    def test_add_and_remove_owner(self) -> None:
        rec = OwnerRecognizer([_alice()])
        rec.add_owner(_bob())
        assert len(rec.known_owners) == 2
        rec.remove_owner("aa:bb:cc:dd:ee:ff")
        assert len(rec.known_owners) == 1

    def test_duplicate_id_replaced(self) -> None:
        rec = OwnerRecognizer([_alice()])
        alice_v2 = OwnerProfile(
            name="Alice-Modified",
            id="aa:bb:cc:dd:ee:ff",
            anchor_position=Position(37.0, -122.0, 100.0),
            trust_level=99.0,
        )
        rec.add_owner(alice_v2)
        assert len(rec.known_owners) == 1
        assert rec.known_owners[0].name == "Alice-Modified"

    def test_last_recognized_tracked(self) -> None:
        rec = OwnerRecognizer([_alice()])
        result = rec.recognize(RecognitionSource.BLE_BEACON, ble_mac_address="AA:BB:CC:DD:EE:FF")
        assert rec.last_recognized is result

    def test_ble_beacon_match_yu_wenzhu(self) -> None:
        rec = OwnerRecognizer([_yu_wenzhu()])
        profile = rec.recognize(RecognitionSource.BLE_BEACON, ble_mac_address="77:88:99:AA:BB:CC")
        assert profile is not None
        assert profile.name == "俞文竹"

    def test_gps_proximity_match_yu_wenzhu(self) -> None:
        rec = OwnerRecognizer([_yu_wenzhu()])
        drone_near = Position(37.422101, -122.08351, 40.0)
        profile = rec.recognize(RecognitionSource.GPS_PROXIMITY, current_drone_position=drone_near)
        assert profile is not None
        assert profile.name == "俞文竹"

    def test_all_three_owners_loadable(self) -> None:
        rec = OwnerRecognizer([_alice(), _bob(), _yu_wenzhu()])
        assert len(rec.known_owners) == 3


class TestCommandInterpreter:
    """Tests for parsing spoken instructions."""

    def test_takeoff_command(self) -> None:
        interp = CommandInterpreter()
        cmd = interp.interpret("take off")
        assert cmd.kind == InstructionKind.TAKEOFF
        assert cmd.trust_required == 0.0

    def test_land_now_command(self) -> None:
        interp = CommandInterpreter()
        cmd = interp.interpret("land now please")
        assert cmd.kind == InstructionKind.LAND_NOW

    def test_follow_me_command(self) -> None:
        interp = CommandInterpreter()
        cmd = interp.interpret("follow me")
        assert cmd.kind == InstructionKind.FOLLOW_ME
        # trust_required=80, alice has 100 → passes
        alice = _alice()
        cmd2 = interp.interpret("follow me", recognized_owner=alice)
        assert cmd2.trust_required <= 80

    def test_unknown_instruction_returns_hold(self) -> None:
        interp = CommandInterpreter()
        cmd = interp.interpret("blabber nonsense")
        assert cmd.kind == InstructionKind.HOLD_POSITION

    def test_trust_gate_rejects_low_trust(self) -> None:
        interp = CommandInterpreter()
        bob = _bob()  # trust_level=50, FOLLOW_ME needs 80
        cmd = interp.interpret("follow me", recognized_owner=bob)
        assert cmd.trust_required == 80.0

    def test_fly_to_with_altitude(self) -> None:
        pos = Position(37.4219, -122.0840, 50.0)
        interp = CommandInterpreter(current_pos=pos)
        cmd = interp.interpret("fly to the park at 75 metres")
        assert cmd.kind == InstructionKind.FLY_TO
        assert cmd.param_position is not None
        assert cmd.param_position.altitude_amsl == 75.0


class TestOwnerConfigLoading:
    """Tests for loading owner profiles from YAML."""

    @pytest.mark.parametrize(
        "path",
        [
            "config/owners/default.yaml",
        ],
    )
    def test_load_owner_profiles(self, path: str, repo_root: pathlib.Path) -> None:
        from src.xautonomousdrone.config import load_owner_profiles
        profiles = load_owner_profiles(repo_root / path)
        assert len(profiles) >= 3
        assert profiles[0]["name"] == "Alice"
        # Check that a known non-first owner appears
        names = [p["name"] for p in profiles]
        assert "俞文竹" in names

    def test_missing_owners_key_raises(self, tmp_path: pathlib.Path) -> None:
        from src.xautonomousdrone.config import load_owner_profiles
        (tmp_path / "bad.yaml").write_text("not_an_owner_list: 1\n")
        with pytest.raises(ValueError, match="'owners' key must be a list"):
            load_owner_profiles(tmp_path / "bad.yaml")

    def test_missing_required_fields_raises(self, tmp_path: pathlib.Path) -> None:
        from src.xautonomousdrone.config import load_owner_profiles
        (tmp_path / "incomplete.yaml").write_text("owners:\n  - name: NoID\n")
        with pytest.raises(ValueError, match="must have name, id"):
            load_owner_profiles(tmp_path / "incomplete.yaml")

    @pytest.mark.parametrize(
        "path",
        ["config/targets/default.yaml"],
    )
    def test_load_target_config(self, path: str, repo_root: pathlib.Path) -> None:
        from src.xautonomousdrone.config import load_target_config
        config = load_target_config(repo_root / path)
        assert config["default_confidence_threshold"] == 0.5
        assert config["supported_types"] == ["person", "vehicle", "animal"]
