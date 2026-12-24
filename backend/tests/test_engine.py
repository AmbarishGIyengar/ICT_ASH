"""
ICT Engine — Unit Tests

Tests cover:
  - Swing detection
  - HTF bias computation
  - State machine transitions (valid + invalid)
  - Displacement detection
  - Acceptance logic
  - Confidence scoring
  - End-to-end engine run
"""
import sys
import pytest
sys.path.insert(0, ".")

from core.models import (
    Candle, Timeframe, HTFBias, MarketState, SignalDirection,
    SweepType, DisplacementDirection, VolatilityRegime, RiskRegime,
    StructureContext, SwingPoint, AcceptanceResult, DisplacementEvent,
    PDArray, LiquidityTier,
)
from core.htf_bias import (
    detect_swing_highs, detect_swing_lows,
    build_structure_context, compute_htf_bias,
)
from core.state_machine import (
    MarketStateMachine, TransitionConditions, AlternatingBOSCounter,
    VALID_TRANSITIONS,
)
from core.liquidity import (
    detect_displacement, check_acceptance, classify_displacement_intent,
)
from core.confidence import compute_confidence, classify_risk_regime
from core.technicals import compute_atr, classify_volatility_regime


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

def make_candle(o, h, l, c, ts=0, v=1000.0, tf=Timeframe.M15) -> Candle:
    return Candle(timestamp=ts, open=o, high=h, low=l, close=c, volume=v, timeframe=tf)


def trending_bearish_candles(n=20) -> list:
    """Simple descending price series with embedded swing structure."""
    candles = []
    base = 25500.0
    for i in range(n):
        drift = -10.0 * (i % 3 + 1)
        o = base + drift
        c = o - 5.0
        h = max(o, c) + 2.0
        l = min(o, c) - 2.0
        candles.append(make_candle(o, h, l, c, ts=i * 60000))
        base = c
    return candles


# ─────────────────────────────────────────────
# SWING DETECTION TESTS
# ─────────────────────────────────────────────

class TestSwingDetection:
    def test_swing_high_detected(self):
        candles = [
            make_candle(100, 100, 95, 98),
            make_candle(98, 110, 97, 105),   # swing high
            make_candle(105, 106, 100, 102),
        ]
        highs = detect_swing_highs(candles)
        assert len(highs) == 1
        assert highs[0].price == 110

    def test_swing_low_detected(self):
        candles = [
            make_candle(100, 105, 98, 102),
            make_candle(102, 103, 90, 91),   # swing low
            make_candle(91, 95, 91, 94),
        ]
        lows = detect_swing_lows(candles)
        assert len(lows) == 1
        assert lows[0].price == 90

    def test_no_swing_on_first_last(self):
        candles = [
            make_candle(100, 110, 95, 105),
            make_candle(105, 108, 100, 102),
            make_candle(102, 103, 99, 100),
        ]
        highs = detect_swing_highs(candles)
        for h in highs:
            assert h.index not in (0, len(candles) - 1)

    def test_multiple_swings(self):
        # Create wave pattern
        prices = [100, 105, 103, 108, 106, 110, 108]
        candles = [make_candle(p - 1, p, p - 2, p, ts=i) for i, p in enumerate(prices)]
        highs = detect_swing_highs(candles)
        assert len(highs) >= 1


# ─────────────────────────────────────────────
# HTF BIAS TESTS
# ─────────────────────────────────────────────

class TestHTFBias:
    def test_bearish_bias(self):
        ctx = StructureContext(
            sh_current=SwingPoint(3, 200, 300, True, True),
            sh_previous=SwingPoint(1, 210, 100, True, True),
            sl_current=SwingPoint(4, 190, 400, False, True),
            sl_previous=SwingPoint(2, 195, 200, False, True),
            last_displacement_direction=DisplacementDirection.DOWN,
        )
        bias = compute_htf_bias(ctx, 195.0)
        assert bias == HTFBias.BEARISH

    def test_bullish_bias(self):
        ctx = StructureContext(
            sh_current=SwingPoint(3, 210, 300, True, True),
            sh_previous=SwingPoint(1, 200, 100, True, True),
            sl_current=SwingPoint(4, 195, 400, False, True),
            sl_previous=SwingPoint(2, 190, 200, False, True),
            last_displacement_direction=DisplacementDirection.UP,
        )
        bias = compute_htf_bias(ctx, 200.0)
        assert bias == HTFBias.BULLISH

    def test_transitional_when_mixed(self):
        # SH is higher but SL is also lower (mixed structure)
        ctx = StructureContext(
            sh_current=SwingPoint(3, 210, 300, True, True),
            sh_previous=SwingPoint(1, 200, 100, True, True),
            sl_current=SwingPoint(4, 185, 400, False, True),  # lower SL
            sl_previous=SwingPoint(2, 190, 200, False, True),
            last_displacement_direction=DisplacementDirection.UP,
        )
        bias = compute_htf_bias(ctx, 200.0)
        assert bias == HTFBias.TRANSITIONAL

    def test_transitional_when_no_swings(self):
        ctx = StructureContext()
        bias = compute_htf_bias(ctx, 100.0)
        assert bias == HTFBias.TRANSITIONAL


# ─────────────────────────────────────────────
# STATE MACHINE TESTS
# ─────────────────────────────────────────────

class TestStateMachine:
    def _cond(self, **kwargs) -> TransitionConditions:
        defaults = dict(
            current_state=MarketState.TREND_CONTINUATION,
            htf_bias=HTFBias.BEARISH,
            ltf_displacement_direction=DisplacementDirection.NONE,
            ltf_displacement_valid=False,
            ltf_bos_detected=None,
            htf_protected_swing_broken=False,
            external_liquidity_swept=False,
            acceptance_confirmed=False,
            volatility_regime=VolatilityRegime.NORMAL,
            alternating_bos_count=0,
            candle_index=1,
            timestamp=1000,
        )
        defaults.update(kwargs)
        return TransitionConditions(**defaults)

    def test_trend_to_repricing(self):
        sm = MarketStateMachine(MarketState.TREND_CONTINUATION)
        cond = self._cond(
            htf_bias=HTFBias.BEARISH,
            ltf_displacement_valid=True,
            ltf_displacement_direction=DisplacementDirection.UP,
            htf_protected_swing_broken=False,
        )
        new_state = sm.evaluate(cond)
        assert new_state == MarketState.REPRICING

    def test_repricing_to_internal_shift(self):
        sm = MarketStateMachine(MarketState.REPRICING)
        cond = self._cond(
            current_state=MarketState.REPRICING,
            ltf_bos_detected="BULLISH_BOS",
            htf_protected_swing_broken=False,
        )
        new_state = sm.evaluate(cond)
        assert new_state == MarketState.INTERNAL_SHIFT

    def test_forbidden_direct_trend_to_reversal(self):
        """TREND_CONTINUATION must NOT jump directly to CONFIRMED_REVERSAL."""
        sm = MarketStateMachine(MarketState.TREND_CONTINUATION)
        assert MarketState.CONFIRMED_REVERSAL not in VALID_TRANSITIONS[MarketState.TREND_CONTINUATION]

    def test_full_reversal_path(self):
        """Test the complete path: TREND → REPRICING → INTERNAL_SHIFT → REVERSAL_PENDING → CONFIRMED_REVERSAL"""
        sm = MarketStateMachine(MarketState.TREND_CONTINUATION)

        # Step 1: → REPRICING
        sm.evaluate(self._cond(
            htf_bias=HTFBias.BEARISH,
            ltf_displacement_valid=True,
            ltf_displacement_direction=DisplacementDirection.UP,
        ))
        assert sm.state == MarketState.REPRICING

        # Step 2: → INTERNAL_SHIFT
        sm.evaluate(self._cond(
            current_state=MarketState.REPRICING,
            ltf_bos_detected="BULLISH_BOS",
            htf_protected_swing_broken=False,
        ))
        assert sm.state == MarketState.INTERNAL_SHIFT

        # Step 3: → REVERSAL_PENDING
        sm.evaluate(self._cond(
            current_state=MarketState.INTERNAL_SHIFT,
            external_liquidity_swept=True,
        ))
        assert sm.state == MarketState.REVERSAL_PENDING

        # Step 4: → CONFIRMED_REVERSAL
        sm.evaluate(self._cond(
            current_state=MarketState.REVERSAL_PENDING,
            htf_protected_swing_broken=True,
            ltf_displacement_valid=True,
            ltf_displacement_direction=DisplacementDirection.UP,
            acceptance_confirmed=True,
            external_liquidity_swept=True,
            reversal_sequence_complete=True,  # v2 requires the full four-step sequence
        ))
        assert sm.state == MarketState.CONFIRMED_REVERSAL

    def test_state_history_logged(self):
        sm = MarketStateMachine()
        sm.evaluate(self._cond(
            htf_bias=HTFBias.BEARISH,
            ltf_displacement_valid=True,
            ltf_displacement_direction=DisplacementDirection.UP,
        ))
        assert len(sm.history) > 0
        assert sm.history[-1].to_state == MarketState.REPRICING

    def test_trend_to_range_on_alternating_bos(self):
        sm = MarketStateMachine()
        cond = self._cond(
            alternating_bos_count=4,
            volatility_regime=VolatilityRegime.LOW,
        )
        sm.evaluate(cond)
        assert sm.state == MarketState.RANGE


# ─────────────────────────────────────────────
# DISPLACEMENT TESTS
# ─────────────────────────────────────────────

class TestDisplacement:
    def test_valid_bearish_displacement(self):
        candle = make_candle(100.0, 100.5, 95.0, 95.2, ts=1000)
        event = detect_displacement(candle, atr=5.0, candle_index=0, threshold=0.6)
        assert event.valid is True
        assert event.direction == DisplacementDirection.DOWN

    def test_invalid_small_body(self):
        candle = make_candle(100.0, 100.5, 99.5, 100.1, ts=1000)
        event = detect_displacement(candle, atr=5.0, candle_index=0, threshold=0.6)
        assert event.valid is False

    def test_bullish_displacement(self):
        candle = make_candle(100.0, 106.0, 99.5, 105.8, ts=1000)
        event = detect_displacement(candle, atr=5.0, candle_index=0, threshold=0.6)
        assert event.valid is True
        assert event.direction == DisplacementDirection.UP


# ─────────────────────────────────────────────
# ACCEPTANCE TESTS
# ─────────────────────────────────────────────

class TestAcceptance:
    def test_acceptance_confirmed(self):
        candles = [make_candle(100, 102, 99, 101, ts=i) for i in range(5)]
        # All close above level 100
        result = check_acceptance(candles, level=100.0, direction=DisplacementDirection.UP, n_required=2)
        assert result.confirmed is True

    def test_acceptance_not_met(self):
        candles = [make_candle(100, 101, 98, 99, ts=i) for i in range(5)]
        result = check_acceptance(candles, level=100.0, direction=DisplacementDirection.UP, n_required=3)
        assert result.confirmed is False


# ─────────────────────────────────────────────
# CONFIDENCE SCORING TESTS
# ─────────────────────────────────────────────

class TestConfidence:
    def test_high_confidence_aligned(self):
        displacement = DisplacementEvent(
            candle_index=0, direction=DisplacementDirection.DOWN,
            strength=85.0, raw_ratio=1.7, atr_at_event=5.0,
            timestamp=1000, valid=True,
        )
        acceptance = AcceptanceResult(
            level=100.0, direction=DisplacementDirection.DOWN,
            closes_beyond=3, required=2, confirmed=True,
        )
        result = compute_confidence(
            htf_bias=HTFBias.BEARISH,
            signal=SignalDirection.SHORT,
            sweep_type=SweepType.EXTERNAL,
            displacement=displacement,
            acceptance=acceptance,
            pd_array=PDArray(swing_high=105.0, swing_low=95.0),
            current_price=103.0,
            volatility_regime=VolatilityRegime.NORMAL,
            state=MarketState.TREND_CONTINUATION,
            liquidity_tier=LiquidityTier.EXTERNAL,  # v2 weights the sweep by its tier
        )
        assert result.final_confidence > 70.0

    def test_low_confidence_misaligned(self):
        displacement = DisplacementEvent(
            candle_index=0, direction=DisplacementDirection.UP,
            strength=25.0, raw_ratio=0.5, atr_at_event=5.0,
            timestamp=1000, valid=False,
        )
        acceptance = AcceptanceResult(
            level=100.0, direction=DisplacementDirection.UP,
            closes_beyond=0, required=2, confirmed=False,
        )
        result = compute_confidence(
            htf_bias=HTFBias.BEARISH,
            signal=SignalDirection.SHORT,
            sweep_type=SweepType.NONE,
            displacement=displacement,
            acceptance=acceptance,
            pd_array=None,
            current_price=97.0,
            volatility_regime=VolatilityRegime.EXTREME,
            state=MarketState.REPRICING,
        )
        assert result.final_confidence < 50.0


# ─────────────────────────────────────────────
# P/D ARRAY TESTS
# ─────────────────────────────────────────────

class TestPDArray:
    def test_premium_bearish_score(self):
        pd = PDArray(swing_high=110.0, swing_low=90.0)
        score = pd.pd_score(105.0, HTFBias.BEARISH)
        assert score == 100.0

    def test_discount_bullish_score(self):
        pd = PDArray(swing_high=110.0, swing_low=90.0)
        score = pd.pd_score(93.0, HTFBias.BULLISH)
        assert score == 100.0

    def test_adverse_location_low_score(self):
        pd = PDArray(swing_high=110.0, swing_low=90.0)
        score = pd.pd_score(93.0, HTFBias.BEARISH)  # in discount, bearish wants premium
        assert score == 20.0


# ─────────────────────────────────────────────
# ATR TESTS
# ─────────────────────────────────────────────

class TestATR:
    def test_atr_length(self):
        candles = [make_candle(100+i, 102+i, 99+i, 101+i, ts=i) for i in range(20)]
        atr = compute_atr(candles, period=14)
        assert len(atr) == len(candles)

    def test_atr_positive(self):
        candles = [make_candle(100+i, 102+i, 99+i, 101+i, ts=i) for i in range(20)]
        atr = compute_atr(candles, period=14)
        assert all(v > 0 for v in atr)


# ─────────────────────────────────────────────
# END-TO-END TEST
# ─────────────────────────────────────────────

class TestEndToEnd:
    def test_engine_runs_without_error(self):
        from engine import ICTEngine, EngineConfig
        from adapters.mock_adapter import get_mock_candle_data

        layer = get_mock_candle_data(seed=1)["INTRADAY"]
        htf, ltf = layer["htf"], layer["ltf"]

        config = EngineConfig(htf_timeframe=Timeframe.H1, ltf_timeframe=Timeframe.M15)
        engine = ICTEngine("TEST", config=config)
        output = engine.run(htf, ltf)

        assert output.htf_bias in HTFBias
        assert output.state in MarketState
        assert output.signal in SignalDirection
        assert 0.0 <= output.confidence <= 100.0
        assert output.stop_loss > 0
        assert output.target > 0

    def test_output_serializes_to_json(self):
        from engine import ICTEngine, EngineConfig
        from adapters.mock_adapter import get_mock_candle_data
        import json

        layer = get_mock_candle_data(seed=2)["INTRADAY"]
        htf, ltf = layer["htf"], layer["ltf"]
        engine = ICTEngine("TEST")
        output = engine.run(htf, ltf)
        d = output.to_dict()
        json_str = json.dumps(d)
        assert "HTF_BIAS" in json_str
        assert "CONFIDENCE" in json_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
