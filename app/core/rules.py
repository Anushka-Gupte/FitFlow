"""Global numeric thresholds and rule constants."""

from datetime import time
from typing import Final

MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD: Final[int] = 48
MIN_REST_DAYS_PER_WEEK: Final[int] = 1
MAX_WEEKLY_VOLUME_INCREASE_PCT: Final[int] = 10
MAX_TRAINING_DAYS_IN_A_ROW: Final[int] = 3
READINESS_LOW_THRESHOLD: Final[int] = 60
READINESS_LOW_INTENSITY_CAP_PCT: Final[int] = 70
READINESS_REST_THRESHOLD: Final[int] = 40
MAX_PLANNER_RETRIES: Final[int] = 3
SESSION_MAY_EXCEED_SLOT: Final[bool] = False
AUTO_APPLY_MAX_CHANGE: Final[frozenset[str]] = frozenset(
    {"intensity_changed", "exercise_swapped"}
)
LLM_TEMPERATURE: Final[float] = 0.2
LLM_MAX_OUTPUT_TOKENS: Final[int] = 4096
LLM_TIMEOUT_SECONDS: Final[int] = 60

READINESS_BASE: Final[int] = 100
SORENESS_PENALTY_PER_POINT: Final[int] = 10
MOOD_PENALTIES: Final[dict[str, int]] = {
    "great": 0,
    "okay": 5,
    "tired_sore": 15,
}
SLEEP_PENALTY_UNDER_5H: Final[int] = 20
SLEEP_PENALTY_5_TO_6H: Final[int] = 15
SLEEP_PENALTY_6_TO_7H: Final[int] = 5
SLEEP_PENALTY_7H_OR_MORE: Final[int] = 0
MISSED_PENALTY_EACH: Final[int] = 5
MISSED_PENALTY_MAX: Final[int] = 15
MISSED_LOOKBACK_DAYS: Final[int] = 7
SESSION_PROMPT_DELAY_MINUTES: Final[int] = 60
MISSED_CHECK_TIME: Final[time] = time(23, 59)
SCHEDULER_MISFIRE_GRACE_SECONDS: Final[int] = 3600

SORENESS_AVOID_MIN: Final[int] = 3
RECOVERY_AVOID_DAYS: Final[int] = 2
MAX_CHANGED_DATES: Final[int] = 3

MAX_FREE_TEXT_CHARS: Final[int] = 500
MAX_CLARIFICATION_ROUNDS: Final[int] = 2
MAX_OVERRIDE_RANGE_DAYS: Final[int] = 31
MAX_OVERRIDE_HORIZON_DAYS: Final[int] = 60
MAX_RESTRICTION_TERMS: Final[int] = 5
MIN_OVERRIDE_DURATION_MIN: Final[int] = 10
INJURY_DURATION_OPTIONS: Final[tuple[int, ...]] = (3, 7, 14)

EXPLAIN_SUMMARY_MAX_CHARS: Final[int] = 200
EXPLAIN_WHY_MAX_ITEMS: Final[int] = 3
EXPLAIN_WHY_ITEM_MAX_CHARS: Final[int] = 160
EXPLAIN_IMPACT_MAX_CHARS: Final[int] = 200
HISTORY_PAGE_SIZE: Final[int] = 5
REVIEW_PROGRESS_MIN_ADHERENCE_PCT: Final[int] = 80
REVIEW_PROGRESS_MAX_AVG_RPE: Final[float] = 8.0
EXPLAIN_BANNED_WORDS: Final[frozenset[str]] = frozenset(
    {
        "diagnose",
        "diagnosis",
        "treat",
        "treatment",
        "cure",
        "heal",
        "healing",
        "prescribe",
        "medication",
    }
)

LOG_LEVEL: Final[str] = "INFO"
RATE_LIMIT_MESSAGES: Final[int] = 20
RATE_LIMIT_WINDOW_SECONDS: Final[int] = 60
RATE_LIMIT_NOTICE_INTERVAL_SECONDS: Final[int] = 60
RATE_LIMIT_IDLE_EVICT_SECONDS: Final[int] = 600
PROCESSED_UPDATES_RETENTION_DAYS: Final[int] = 3
SIM_DEFAULT_USERS: Final[int] = 20
SIM_DEFAULT_WEEKS: Final[int] = 4
SIM_DEFAULT_SEED: Final[int] = 42
REAL_LLM_MAX_CALLS_DEFAULT: Final[int] = 150
