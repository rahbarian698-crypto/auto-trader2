
# ============================================================
# STANDARD LIBRARY IMPORTS
# ============================================================

from __future__ import annotations

import os
import sys
import json
import time
import math
import uuid
import queue
import signal
import logging
import threading
import traceback

from pathlib import Path
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone, timedelta
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Set,
    Callable,
)

# ============================================================
# THIRD-PARTY DEPENDENCY CHECKS
# ============================================================

try:
    import MetaTrader5 as mt5
except ImportError as exc:
    raise SystemExit(
        "\n"
        "MetaTrader5 is not installed.\n"
        "Install it with:\n"
        "    pip install MetaTrader5\n"
    ) from exc

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "\n"
        "NumPy is not installed.\n"
        "Install it with:\n"
        "    pip install numpy\n"
    ) from exc

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "\n"
        "Pandas is not installed.\n"
        "Install it with:\n"
        "    pip install pandas\n"
    ) from exc


# ============================================================
# APPLICATION IDENTITY
# ============================================================

APP_NAME = "AI Adaptive MT5 Trader"
APP_VERSION = "0.1.0-foundation"
APP_ID = "AI_ADAPTIVE_MT5_TRADER"

SUPPORTED_ASSET_CLASSES = {
    "FOREX",
    "GOLD",
}

SUPPORTED_TIMEFRAMES = (
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
)


# ============================================================
# DIRECTORY STRUCTURE
# ============================================================

APP_DIR = Path(__file__).resolve().parent

DATA_DIR = APP_DIR / "data"
MODELS_DIR = APP_DIR / "models"
LOGS_DIR = APP_DIR / "logs"
RESULTS_DIR = APP_DIR / "results"
REPORTS_DIR = APP_DIR / "reports"
BACKTEST_DIR = APP_DIR / "backtests"
CACHE_DIR = APP_DIR / "cache"
CONFIG_DIR = APP_DIR / "config"

for directory in (
    DATA_DIR,
    MODELS_DIR,
    LOGS_DIR,
    RESULTS_DIR,
    REPORTS_DIR,
    BACKTEST_DIR,
    CACHE_DIR,
    CONFIG_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


CONFIG_FILE = CONFIG_DIR / "config.json"
STATE_FILE = CONFIG_DIR / "runtime_state.json"


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULT_CONFIG: Dict[str, Any] = {

    # --------------------------------------------------------
    # GENERAL
    # --------------------------------------------------------

    "app": {
        "name": APP_NAME,
        "version": APP_VERSION,
        "timezone": "UTC",
    },

    # --------------------------------------------------------
    # MT5
    # --------------------------------------------------------

    "mt5": {
        "terminal_path": "",
        "login": 0,
        "password": "",
        "server": "",

        # IMPORTANT:
        # The account currently selected in the user's MT5
        # terminal is used when login credentials are not supplied.
        "use_current_terminal_account": True,

        "connection_timeout_seconds": 30,
        "shutdown_on_exit": True,
    },

    # --------------------------------------------------------
    # TRADING SAFETY
    # --------------------------------------------------------

    "trading": {

        # NEVER enable automatically.
        "live_trading": False,

        # Simulation remains available for later testing.
        "paper_trading": True,

        "magic_number": 481726,

        "max_open_positions_total": 5,
        "max_positions_per_symbol": 2,

        "risk_per_trade_percent": 0.50,

        "max_account_drawdown_percent": 10.0,
        "max_daily_loss_percent": 3.0,

        "max_spread_points": 50,

        "default_deviation_points": 20,

        "allow_forex": True,
        "allow_gold": True,

        "require_stop_loss": True,
        "require_take_profit": True,

        "minimum_reward_risk": 1.50,

        "allow_hedging": False,
    },

    # --------------------------------------------------------
    # MARKET SCANNING
    # --------------------------------------------------------

    "scanner": {
        "enabled": True,

        "scan_interval_seconds": 30,

        "max_symbols": 30,

        "timeframe": "H1",

        "minimum_confidence_percent": 60.0,

        "minimum_opportunity_score": 60.0,

        "avoid_unknown_regimes": True,
    },

    # --------------------------------------------------------
    # HISTORICAL DATA
    # --------------------------------------------------------

    "data": {

        # Later Part 2 will use date-based acquisition.
        "history_start": "2016-01-01",

        "timeframes": [
            "M5",
            "M15",
            "M30",
            "H1",
            "H4",
            "D1",
        ],

        "cache_format": "parquet",

        "download_chunk_size": 50000,

        "max_retries": 3,

        "retry_delay_seconds": 2,

        "minimum_bars_required": 5000,
    },

    # --------------------------------------------------------
    # MODEL SETTINGS
    # --------------------------------------------------------

    "models": {

        "sequence_length": 64,

        "prediction_horizon_bars": 5,

        "validation_percent": 15.0,

        "test_percent": 15.0,

        "random_seed": 42,

        "use_gpu_if_available": True,

    },

    # --------------------------------------------------------
    # REINFORCEMENT LEARNING
    # --------------------------------------------------------

    "reinforcement_learning": {

        "enabled": True,

        "algorithm": "DQN",

        "episodes": 300,

        "replay_buffer_size": 100000,

        "batch_size": 128,

        "gamma": 0.99,

        "learning_rate": 0.0003,

        "epsilon_start": 1.0,

        "epsilon_end": 0.05,

        "epsilon_decay": 0.995,

        "target_update_frequency": 250,

    },

    # --------------------------------------------------------
    # BACKTESTING
    # --------------------------------------------------------

    "backtesting": {

        "initial_balance": 10000.0,

        "commission_per_lot": 0.0,

        "slippage_points": 2,

        "spread_multiplier": 1.0,

    },

    # --------------------------------------------------------
    # SYSTEM
    # --------------------------------------------------------

    "system": {

        "log_level": "INFO",

        "save_runtime_state": True,

        "heartbeat_interval_seconds": 5,

    },
}


# ============================================================
# CONFIGURATION MANAGER
# ============================================================

class ConfigManager:
    """
    Handles persistent application configuration.

    Configuration is deliberately centralized so later modules
    do not each maintain their own independent settings.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = {}

        self.load()

    # --------------------------------------------------------
    # Deep merge
    # --------------------------------------------------------

    @staticmethod
    def _deep_merge(
        base: Dict[str, Any],
        override: Dict[str, Any],
    ) -> Dict[str, Any]:

        result = dict(base)

        for key, value in override.items():

            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = ConfigManager._deep_merge(
                    result[key],
                    value,
                )

            else:
                result[key] = value

        return result

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    def load(self) -> None:

        with self._lock:

            loaded: Dict[str, Any] = {}

            if self.path.exists():

                try:

                    with self.path.open(
                        "r",
                        encoding="utf-8",
                    ) as file:

                        loaded = json.load(file)

                    if not isinstance(loaded, dict):
                        loaded = {}

                except (
                    json.JSONDecodeError,
                    OSError,
                ):

                    loaded = {}

            self.data = self._deep_merge(
                DEFAULT_CONFIG,
                loaded,
            )

            self.save()

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    def save(self) -> None:

        with self._lock:

            temporary = self.path.with_suffix(".tmp")

            with temporary.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    self.data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            temporary.replace(self.path)

    # --------------------------------------------------------
    # Get
    # --------------------------------------------------------

    def get(
        self,
        section: str,
        key: Optional[str] = None,
        default: Any = None,
    ) -> Any:

        with self._lock:

            section_data = self.data.get(
                section,
                {},
            )

            if key is None:
                return section_data

            if not isinstance(section_data, dict):
                return default

            return section_data.get(
                key,
                default,
            )

    # --------------------------------------------------------
    # Set
    # --------------------------------------------------------

    def set(
        self,
        section: str,
        key: str,
        value: Any,
        save: bool = True,
    ) -> None:

        with self._lock:

            if section not in self.data:
                self.data[section] = {}

            if not isinstance(
                self.data[section],
                dict,
            ):
                self.data[section] = {}

            self.data[section][key] = value

            if save:
                self.save()


# Global configuration manager.

CONFIG = ConfigManager(CONFIG_FILE)


# ============================================================
# LOGGING
# ============================================================

LOG_FILE = LOGS_DIR / "ai_adaptive_mt5_trader.log"


def create_logger() -> logging.Logger:

    logger = logging.getLogger(APP_ID)

    logger.setLevel(
        getattr(
            logging,
            str(
                CONFIG.get(
                    "system",
                    "log_level",
                    "INFO",
                )
            ).upper(),
            logging.INFO,
        )
    )

    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(
        sys.stdout
    )

    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = create_logger()


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def utc_now() -> datetime:
    """Return timezone-aware UTC time."""

    return datetime.now(timezone.utc)


def timestamp_string() -> str:
    """Human-readable UTC timestamp."""

    return utc_now().strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except (
        TypeError,
        ValueError,
    ):
        return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:

    try:
        return int(value)

    except (
        TypeError,
        ValueError,
    ):
        return default


def clamp(
    value: float,
    minimum: float,
    maximum: float,
) -> float:

    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class AccountSnapshot:
    login: int = 0
    server: str = ""
    currency: str = ""

    balance: float = 0.0
    equity: float = 0.0
    profit: float = 0.0

    margin: float = 0.0
    margin_free: float = 0.0
    margin_level: float = 0.0

    leverage: int = 0

    trade_allowed: bool = False
    trade_expert: bool = False

    timestamp: str = ""


@dataclass
class SymbolInfo:
    name: str
    asset_class: str

    description: str = ""
    currency_base: str = ""
    currency_profit: str = ""
    currency_margin: str = ""

    visible: bool = False
    trade_mode: int = 0

    digits: int = 0

    point: float = 0.0
    tick_size: float = 0.0
    tick_value: float = 0.0

    volume_min: float = 0.0
    volume_max: float = 0.0
    volume_step: float = 0.0

    spread_points: int = 0
    stops_level: int = 0
    freeze_level: int = 0

    bid: float = 0.0
    ask: float = 0.0

    last_update: str = ""


# ============================================================
# MT5 ENGINE
# ============================================================

class MT5Engine:
    """
    Central MT5 gateway.

    Later modules should communicate with MT5 through this
    class rather than scattering mt5.* calls throughout the
    application.
    """

    def __init__(self):

        self.connected = False

        self.account: Optional[AccountSnapshot] = None

        self.connection_time: Optional[datetime] = None

        self._lock = threading.RLock()

        self._initialized_by_us = False

    # --------------------------------------------------------
    # Initialize MT5
    # --------------------------------------------------------

    def connect(self) -> bool:

        with self._lock:

            if self.connected:
                return True

            terminal_path = CONFIG.get(
                "mt5",
                "terminal_path",
                "",
            )

            try:

                if terminal_path:

                    success = mt5.initialize(
                        path=terminal_path,
                        timeout=int(
                            CONFIG.get(
                                "mt5",
                                "connection_timeout_seconds",
                                30,
                            )
                        ) * 1000,
                    )

                else:

                    success = mt5.initialize(
                        timeout=int(
                            CONFIG.get(
                                "mt5",
                                "connection_timeout_seconds",
                                30,
                            )
                        ) * 1000,
                    )

            except Exception:

                logger.exception(
                    "Unexpected exception while initializing MT5."
                )

                return False

            if not success:

                logger.error(
                    "MT5 initialization failed: %s",
                    mt5.last_error(),
                )

                return False

            self._initialized_by_us = True

            # ------------------------------------------------
            # Optional explicit login
            # ------------------------------------------------

            use_current = CONFIG.get(
                "mt5",
                "use_current_terminal_account",
                True,
            )

            login = safe_int(
                CONFIG.get(
                    "mt5",
                    "login",
                    0,
                )
            )

            password = CONFIG.get(
                "mt5",
                "password",
                "",
            )

            server = CONFIG.get(
                "mt5",
                "server",
                "",
            )

            if (
                not use_current
                and login
                and password
                and server
            ):

                authorized = mt5.login(
                    login=login,
                    password=password,
                    server=server,
                )

                if not authorized:

                    logger.error(
                        "MT5 login failed: %s",
                        mt5.last_error(),
                    )

                    self.disconnect()

                    return False

            # ------------------------------------------------
            # Validate account
            # ------------------------------------------------

            account = mt5.account_info()

            if account is None:

                logger.error(
                    "MT5 connected but account_info() returned None: %s",
                    mt5.last_error(),
                )

                self.disconnect()

                return False

            self.connected = True

            self.connection_time = utc_now()

            self.account = self._account_snapshot(
                account
            )

            logger.info(
                "MT5 connected successfully. "
                "Login=%s Server=%s Balance=%.2f Equity=%.2f",
                self.account.login,
                self.account.server,
                self.account.balance,
                self.account.equity,
            )

            return True

    # --------------------------------------------------------
    # Disconnect
    # --------------------------------------------------------

    def disconnect(self) -> None:

        with self._lock:

            if self._initialized_by_us:

                try:
                    mt5.shutdown()

                except Exception:

                    logger.exception(
                        "Exception while shutting down MT5."
                    )

            self.connected = False
            self.account = None
            self.connection_time = None
            self._initialized_by_us = False

            logger.info(
                "MT5 connection closed."
            )

    # --------------------------------------------------------
    # Account conversion
    # --------------------------------------------------------

    @staticmethod
    def _account_snapshot(account: Any) -> AccountSnapshot:

        return AccountSnapshot(

            login=safe_int(
                getattr(account, "login", 0)
            ),

            server=str(
                getattr(account, "server", "")
            ),

            currency=str(
                getattr(account, "currency", "")
            ),

            balance=safe_float(
                getattr(account, "balance", 0)
            ),

            equity=safe_float(
                getattr(account, "equity", 0)
            ),

            profit=safe_float(
                getattr(account, "profit", 0)
            ),

            margin=safe_float(
                getattr(account, "margin", 0)
            ),

            margin_free=safe_float(
                getattr(account, "margin_free", 0)
            ),

            margin_level=safe_float(
                getattr(account, "margin_level", 0)
            ),

            leverage=safe_int(
                getattr(account, "leverage", 0)
            ),

            trade_allowed=bool(
                getattr(
                    account,
                    "trade_allowed",
                    False,
                )
            ),

            trade_expert=bool(
                getattr(
                    account,
                    "trade_expert",
                    False,
                )
            ),

            timestamp=timestamp_string(),
        )

    # --------------------------------------------------------
    # Refresh account
    # --------------------------------------------------------

    def get_account_snapshot(
        self,
    ) -> Optional[AccountSnapshot]:

        with self._lock:

            if not self.connected:

                return None

            try:

                account = mt5.account_info()

            except Exception:

                logger.exception(
                    "Failed to retrieve MT5 account information."
                )

                return None

            if account is None:

                logger.error(
                    "MT5 account_info() returned None: %s",
                    mt5.last_error(),
                )

                return None

            self.account = self._account_snapshot(
                account
            )

            return self.account

    # --------------------------------------------------------
    # Terminal information
    # --------------------------------------------------------

    def terminal_info(self) -> Dict[str, Any]:

        if not self.connected:
            return {}

        try:

            info = mt5.terminal_info()

            if info is None:
                return {}

            return {
                "connected": bool(
                    getattr(
                        info,
                        "connected",
                        False,
                    )
                ),
                "trade_allowed": bool(
                    getattr(
                        info,
                        "trade_allowed",
                        False,
                    )
                ),
                "tradeapi_disabled": bool(
                    getattr(
                        info,
                        "tradeapi_disabled",
                        False,
                    )
                ),
                "build": safe_int(
                    getattr(
                        info,
                        "build",
                        0,
                    )
                ),
                "community_account": bool(
                    getattr(
                        info,
                        "community_account",
                        False,
                    )
                ),
            }

        except Exception:

            logger.exception(
                "Failed to retrieve terminal information."
            )

            return {}

    # --------------------------------------------------------
    # Symbol visibility
    # --------------------------------------------------------

    def ensure_symbol_visible(
        self,
        symbol: str,
    ) -> bool:

        if not self.connected:
            return False

        try:

            info = mt5.symbol_info(symbol)

            if info is None:
                return False

            if info.visible:
                return True

            selected = mt5.symbol_select(
                symbol,
                True,
            )

            if not selected:

                logger.warning(
                    "Could not make symbol visible: %s",
                    symbol,
                )

                return False

            return True

        except Exception:

            logger.exception(
                "Symbol visibility operation failed: %s",
                symbol,
            )

            return False

    # --------------------------------------------------------
    # Raw symbol information
    # --------------------------------------------------------

    def get_symbol_info(
        self,
        symbol: str,
    ) -> Optional[SymbolInfo]:

        if not self.connected:
            return None

        if not self.ensure_symbol_visible(symbol):
            return None

        try:

            info = mt5.symbol_info(symbol)

            if info is None:
                return None

            name = str(
                getattr(
                    info,
                    "name",
                    symbol,
                )
            )

            upper = name.upper()

            if (
                "XAU" in upper
                or "GOLD" in upper
            ):
                asset_class = "GOLD"

            else:
                asset_class = "FOREX"

            return SymbolInfo(

                name=name,
                asset_class=asset_class,

                description=str(
                    getattr(
                        info,
                        "description",
                        "",
                    )
                ),

                currency_base=str(
                    getattr(
                        info,
                        "currency_base",
                        "",
                    )
                ),

                currency_profit=str(
                    getattr(
                        info,
                        "currency_profit",
                        "",
                    )
                ),

                currency_margin=str(
                    getattr(
                        info,
                        "currency_margin",
                        "",
                    )
                ),

                visible=bool(
                    getattr(
                        info,
                        "visible",
                        False,
                    )
                ),

                trade_mode=safe_int(
                    getattr(
                        info,
                        "trade_mode",
                        0,
                    )
                ),

                digits=safe_int(
                    getattr(
                        info,
                        "digits",
                        0,
                    )
                ),

                point=safe_float(
                    getattr(
                        info,
                        "point",
                        0,
                    )
                ),

                tick_size=safe_float(
                    getattr(
                        info,
                        "trade_tick_size",
                        0,
                    )
                ),

                tick_value=safe_float(
                    getattr(
                        info,
                        "trade_tick_value",
                        0,
                    )
                ),

                volume_min=safe_float(
                    getattr(
                        info,
                        "volume_min",
                        0,
                    )
                ),

                volume_max=safe_float(
                    getattr(
                        info,
                        "volume_max",
                        0,
                    )
                ),

                volume_step=safe_float(
                    getattr(
                        info,
                        "volume_step",
                        0,
                    )
                ),

                spread_points=safe_int(
                    getattr(
                        info,
                        "spread",
                        0,
                    )
                ),

                stops_level=safe_int(
                    getattr(
                        info,
                        "trade_stops_level",
                        0,
                    )
                ),

                freeze_level=safe_int(
                    getattr(
                        info,
                        "trade_freeze_level",
                        0,
                    )
                ),

                bid=safe_float(
                    getattr(
                        info,
                        "bid",
                        0,
                    )
                ),

                ask=safe_float(
                    getattr(
                        info,
                        "ask",
                        0,
                    )
                ),

                last_update=timestamp_string(),
            )

        except Exception:

            logger.exception(
                "Failed to retrieve symbol information: %s",
                symbol,
            )

            return None

    # --------------------------------------------------------
    # Discover tradeable Forex + Gold symbols
    # --------------------------------------------------------

    def discover_symbols(
        self,
        limit: Optional[int] = None,
    ) -> List[SymbolInfo]:

        if not self.connected:
            return []

        try:

            symbols = mt5.symbols_get()

        except Exception:

            logger.exception(
                "Failed to retrieve MT5 symbols."
            )

            return []

        if symbols is None:
            return []

        discovered: List[SymbolInfo] = []

        forex_tokens = (
            "USD",
            "EUR",
            "GBP",
            "JPY",
            "CHF",
            "CAD",
            "AUD",
            "NZD",
        )

        for raw in symbols:

            name = str(
                getattr(
                    raw,
                    "name",
                    "",
                )
            )

            if not name:
                continue

            upper = name.upper()

            is_gold = (
                "XAU" in upper
                or "GOLD" in upper
            )

            is_forex = (
                any(
                    token in upper
                    for token in forex_tokens
                )
                and not is_gold
            )

            if not (
                is_gold
                or is_forex
            ):
                continue

            info = self.get_symbol_info(name)

            if info is None:
                continue

            # Ignore symbols that cannot provide a usable quote.
            if (
                info.point <= 0
                or info.digits < 0
            ):
                continue

            discovered.append(info)

        # ----------------------------------------------------
        # Prefer lower-spread symbols.
        # ----------------------------------------------------

        discovered.sort(
            key=lambda item: (
                0 if item.asset_class == "GOLD" else 1,
                item.spread_points
                if item.spread_points >= 0
                else 999999,
                item.name,
            )
        )

        if limit is None:

            limit = safe_int(
                CONFIG.get(
                    "scanner",
                    "max_symbols",
                    30,
                ),
                30,
            )

        return discovered[:max(1, limit)]

    # --------------------------------------------------------
    # Symbol tick
    # --------------------------------------------------------

    def get_tick(
        self,
        symbol: str,
    ) -> Optional[Dict[str, float]]:

        if not self.connected:
            return None

        if not self.ensure_symbol_visible(symbol):
            return None

        try:

            tick = mt5.symbol_info_tick(symbol)

            if tick is None:
                return None

            return {
                "bid": safe_float(
                    getattr(
                        tick,
                        "bid",
                        0,
                    )
                ),
                "ask": safe_float(
                    getattr(
                        tick,
                        "ask",
                        0,
                    )
                ),
                "last": safe_float(
                    getattr(
                        tick,
                        "last",
                        0,
                    )
                ),
                "volume": safe_float(
                    getattr(
                        tick,
                        "volume",
                        0,
                    )
                ),
                "time": safe_int(
                    getattr(
                        tick,
                        "time",
                        0,
                    )
                ),
            }

        except Exception:

            logger.exception(
                "Failed to retrieve tick for %s",
                symbol,
            )

            return None

    # --------------------------------------------------------
    # Market is usable?
    # --------------------------------------------------------

    def market_is_usable(
        self,
        symbol: str,
    ) -> Tuple[bool, str]:

        if not self.connected:
            return False, "MT5 is not connected."

        info = self.get_symbol_info(symbol)

        if info is None:
            return False, "Symbol information unavailable."

        tick = self.get_tick(symbol)

        if tick is None:
            return False, "No current tick."

        if tick["bid"] <= 0:
            return False, "Invalid bid."

        if tick["ask"] <= 0:
            return False, "Invalid ask."

        if tick["ask"] < tick["bid"]:
            return False, "Invalid spread."

        max_spread = safe_int(
            CONFIG.get(
                "trading",
                "max_spread_points",
                50,
            ),
            50,
        )

        current_spread = (
            (tick["ask"] - tick["bid"])
            / info.point
            if info.point > 0
            else float("inf")
        )

        if current_spread > max_spread:
            return (
                False,
                f"Spread too high: "
                f"{current_spread:.1f} points.",
            )

        return True, "OK"


# ============================================================
# RUNTIME STATE
# ============================================================

class RuntimeState:
    """
    Small persistent state container.

    This will later hold:
        - current strategy state
        - drawdown state
        - daily P/L
        - model versions
        - active trading status
        - emergency-stop state
    """

    def __init__(self, path: Path):

        self.path = Path(path)

        self._lock = threading.RLock()

        self.data: Dict[str, Any] = {

            "started_at": timestamp_string(),

            "last_heartbeat": "",

            "live_trading": bool(
                CONFIG.get(
                    "trading",
                    "live_trading",
                    False,
                )
            ),

            "emergency_stop": False,

            "daily_start_balance": None,

            "peak_equity": None,

            "models": {},

            "last_error": None,
        }

        self.load()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    def load(self) -> None:

        with self._lock:

            if not self.path.exists():
                return

            try:

                with self.path.open(
                    "r",
                    encoding="utf-8",
                ) as file:

                    saved = json.load(file)

                if isinstance(saved, dict):
                    self.data.update(saved)

            except Exception:

                logger.exception(
                    "Failed to load runtime state."
                )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    def save(self) -> None:

        if not CONFIG.get(
            "system",
            "save_runtime_state",
            True,
        ):
            return

        with self._lock:

            try:

                temporary = self.path.with_suffix(
                    ".tmp"
                )

                with temporary.open(
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        self.data,
                        file,
                        indent=4,
                        ensure_ascii=False,
                    )

                temporary.replace(
                    self.path
                )

            except Exception:

                logger.exception(
                    "Failed to save runtime state."
                )

    # --------------------------------------------------------
    # Set
    # --------------------------------------------------------

    def set(
        self,
        key: str,
        value: Any,
        save: bool = True,
    ) -> None:

        with self._lock:

            self.data[key] = value

            if save:
                self.save()

    # --------------------------------------------------------
    # Get
    # --------------------------------------------------------

    def get(
        self,
        key: str,
        default: Any = None,
    ) -> Any:

        with self._lock:

            return self.data.get(
                key,
                default,
            )


RUNTIME_STATE = RuntimeState(
    STATE_FILE
)


# ============================================================
# APPLICATION CONTROLLER
# ============================================================

class ApplicationController:
    """
    Foundation-level application lifecycle manager.

    Later parts will attach:
        DataEngine
        FeatureEngine
        ML engines
        RL engine
        RiskEngine
        ExecutionEngine
        GUI
    """

    def __init__(self):

        self.mt5 = MT5Engine()

        self.running = False

        self.shutdown_event = threading.Event()

        self.started_at: Optional[datetime] = None

    # --------------------------------------------------------
    # Start
    # --------------------------------------------------------

    def start(self) -> bool:

        if self.running:
            return True

        logger.info(
            "Starting %s %s",
            APP_NAME,
            APP_VERSION,
        )

        logger.info(
            "Application directory: %s",
            APP_DIR,
        )

        # ----------------------------------------------------
        # Safety assertion
        # ----------------------------------------------------

        live = bool(
            CONFIG.get(
                "trading",
                "live_trading",
                False,
            )
        )

        paper = bool(
            CONFIG.get(
                "trading",
                "paper_trading",
                True,
            )
        )

        if live:

            logger.warning(
                "LIVE TRADING FLAG IS ENABLED."
            )

        else:

            logger.info(
                "Live trading is DISABLED."
            )

        logger.info(
            "Paper trading: %s",
            paper,
        )

        # ----------------------------------------------------
        # MT5 connection
        # ----------------------------------------------------

        if not self.mt5.connect():

            logger.error(
                "Application startup failed: "
                "MT5 connection unavailable."
            )

            return False

        self.running = True

        self.started_at = utc_now()

        RUNTIME_STATE.set(
            "started_at",
            timestamp_string(),
        )

        account = self.mt5.get_account_snapshot()

        if account:

            RUNTIME_STATE.set(
                "daily_start_balance",
                account.balance,
            )

            RUNTIME_STATE.set(
                "peak_equity",
                account.equity,
            )

        logger.info(
            "Application foundation started successfully."
        )

        return True

    # --------------------------------------------------------
    # Heartbeat
    # --------------------------------------------------------

    def heartbeat(self) -> None:

        if not self.running:
            return

        RUNTIME_STATE.set(
            "last_heartbeat",
            timestamp_string(),
            save=False,
        )

    # --------------------------------------------------------
    # Shutdown
    # --------------------------------------------------------

    def shutdown(self) -> None:

        if not self.running:
            return

        logger.info(
            "Shutting down application..."
        )

        self.running = False

        self.shutdown_event.set()

        RUNTIME_STATE.set(
            "last_heartbeat",
            timestamp_string(),
            save=False,
        )

        RUNTIME_STATE.save()

        if CONFIG.get(
            "mt5",
            "shutdown_on_exit",
            True,
        ):

            self.mt5.disconnect()

        logger.info(
            "Application shutdown complete."
        )


# ============================================================
# SIGNAL HANDLING
# ============================================================

APP_CONTROLLER: Optional[
    ApplicationController
] = None


def handle_shutdown_signal(
    signum: int,
    frame: Any,
) -> None:

    logger.info(
        "Received shutdown signal: %s",
        signum,
    )

    if APP_CONTROLLER is not None:
        APP_CONTROLLER.shutdown()


# ============================================================
# FOUNDATION DIAGNOSTICS
# ============================================================

def run_foundation_diagnostics(
    controller: ApplicationController,
) -> Dict[str, Any]:

    diagnostics: Dict[str, Any] = {

        "application": {
            "name": APP_NAME,
            "version": APP_VERSION,
            "python": sys.version,
            "platform": sys.platform,
        },

        "directories": {
            "app": str(APP_DIR),
            "data": str(DATA_DIR),
            "models": str(MODELS_DIR),
            "logs": str(LOGS_DIR),
            "results": str(RESULTS_DIR),
        },

        "mt5": {
            "connected": controller.mt5.connected,
            "terminal": controller.mt5.terminal_info(),
        },

        "account": None,

        "symbols": [],
    }

    account = controller.mt5.get_account_snapshot()

    if account:

        diagnostics["account"] = asdict(
            account
        )

    symbols = controller.mt5.discover_symbols(
        limit=10
    )

    diagnostics["symbols"] = [
        asdict(symbol)
        for symbol in symbols
    ]

    return diagnostics


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    global APP_CONTROLLER

    # --------------------------------------------------------
    # Register operating-system shutdown signals.
    # --------------------------------------------------------

    signal.signal(
        signal.SIGINT,
        handle_shutdown_signal,
    )

    if hasattr(
        signal,
        "SIGTERM",
    ):
        signal.signal(
            signal.SIGTERM,
            handle_shutdown_signal,
        )

    # --------------------------------------------------------
    # Create controller.
    # --------------------------------------------------------

    controller = ApplicationController()

    APP_CONTROLLER = controller

    # --------------------------------------------------------
    # Start foundation.
    # --------------------------------------------------------

    if not controller.start():

        logger.error(
            "Foundation startup failed."
        )

        return 1

    # --------------------------------------------------------
    # Diagnostics.
    # --------------------------------------------------------

    diagnostics = run_foundation_diagnostics(
        controller
    )

    logger.info(
        "Foundation diagnostics:\n%s",
        json.dumps(
            diagnostics,
            indent=2,
            default=str,
        ),
    )

    # --------------------------------------------------------
    # Basic heartbeat loop.
    #
    # This will later be replaced by the full autonomous
    # engine and GUI event system.
    # --------------------------------------------------------

    logger.info(
        "Part 1 is running in FOUNDATION mode."
    )

    logger.info(
        "No automated trading strategy is active."
    )

    try:

        while controller.running:

            controller.heartbeat()

            time.sleep(
                max(
                    1,
                    safe_int(
                        CONFIG.get(
                            "system",
                            "heartbeat_interval_seconds",
                            5,
                        ),
                        5,
                    ),
                )
            )

    except KeyboardInterrupt:

        logger.info(
            "Keyboard interrupt received."
        )

    except Exception:

        logger.exception(
            "Fatal application exception."
        )

        RUNTIME_STATE.set(
            "last_error",
            traceback.format_exc(),
        )

        return 1

    finally:

        controller.shutdown()

    return 0



# ============================================================
# PART 2 — DATA ENGINE + FEATURE ENGINEERING
# ============================================================

class DataEngine:
    """
    Handles:
      - MT5 historical data retrieval
      - local caching
      - incremental updates
      - duplicate removal
      - timeframe management
    """

    def __init__(self, mt5_engine):
        self.mt5 = mt5_engine

    def _cache_path(self, symbol, timeframe):
        safe_symbol = symbol.replace("/", "_").replace("\\", "_")
        return DATA_DIR / f"{safe_symbol}_{timeframe}.parquet"

    def load_cached(self, symbol, timeframe):
        path = self._cache_path(symbol, timeframe)

        if not PARQUET_AVAILABLE or not path.exists():
            return pd.DataFrame()

        try:
            df = pd.read_parquet(path)

            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"])
                df.set_index("time", inplace=True)

            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)

            return df.sort_index()

        except Exception as exc:
            logger.warning(
                f"Failed to load cache for {symbol} {timeframe}: {exc}"
            )
            return pd.DataFrame()

    def save_cached(self, symbol, timeframe, df):
        if df is None or df.empty or not PARQUET_AVAILABLE:
            return False

        path = self._cache_path(symbol, timeframe)

        try:
            save_df = df.copy()

            if isinstance(save_df.index, pd.DatetimeIndex):
                save_df = save_df.reset_index()

            save_df.to_parquet(
                path,
                engine="pyarrow",
                index=False
            )

            return True

        except Exception as exc:
            logger.error(
                f"Failed to save cache for {symbol} {timeframe}: {exc}"
            )
            return False

    def get_history(
        self,
        symbol,
        timeframe="H1",
        bars=100000,
        refresh=True
    ):
        """
        Returns chronological OHLCV data.

        The MT5 terminal remains the actual source of market data.
        Local parquet is only a cache.
        """

        cached = self.load_cached(symbol, timeframe)

        if not refresh and not cached.empty:
            return cached

        try:
            fresh = self.mt5.fetch_history_chunked(
                symbol,
                timeframe,
                max_bars=bars
            )
        except Exception as exc:
            logger.error(
                f"History retrieval failed for {symbol}: {exc}"
            )
            fresh = pd.DataFrame()

        if fresh.empty:
            return cached

        if cached.empty:
            combined = fresh
        else:
            combined = pd.concat([cached, fresh])

        combined = combined[
            ~combined.index.duplicated(keep="last")
        ]

        combined.sort_index(inplace=True)

        # Keep only the requested number of bars.
        if len(combined) > bars:
            combined = combined.iloc[-bars:]

        self.save_cached(symbol, timeframe, combined)

        return combined

    def update_recent(self, symbol, timeframe="H1"):
        """
        Lightweight update used by the live scanner.
        """

        cached = self.load_cached(symbol, timeframe)

        try:
            recent = self.mt5.fetch_history_chunked(
                symbol,
                timeframe,
                max_bars=2000
            )
        except Exception as exc:
            logger.warning(
                f"Recent update failed for {symbol}: {exc}"
            )
            return cached

        if recent.empty:
            return cached

        if cached.empty:
            combined = recent
        else:
            combined = pd.concat([cached, recent])

        combined = combined[
            ~combined.index.duplicated(keep="last")
        ]

        combined.sort_index(inplace=True)

        self.save_cached(symbol, timeframe, combined)

        return combined


# ============================================================
# FEATURE ENGINE
# ============================================================

class FeatureEngine:
    """
    Converts raw MT5 OHLCV data into ML-ready features.

    Important:
      - Features only use information available at the current bar.
      - Targets use FUTURE prices.
      - This separation is critical to prevent look-ahead leakage.
    """

    @staticmethod
    def _safe_div(a, b):
        return a / (b.replace(0, np.nan) + 1e-12)

    @staticmethod
    def engineer(df, specs=None):
        if df is None or df.empty:
            return pd.DataFrame()

        data = df.copy()

        required = [
            "open",
            "high",
            "low",
            "close",
            "tick_volume"
        ]

        missing = [
            col for col in required
            if col not in data.columns
        ]

        if missing:
            logger.error(
                f"Missing OHLCV columns: {missing}"
            )
            return pd.DataFrame()

        data.sort_index(inplace=True)

        # ----------------------------------------------------
        # BASIC RETURNS
        # ----------------------------------------------------

        data["return_1"] = data["close"].pct_change()

        data["return_3"] = (
            data["close"].pct_change(3)
        )

        data["return_5"] = (
            data["close"].pct_change(5)
        )

        data["return_10"] = (
            data["close"].pct_change(10)
        )

        # ----------------------------------------------------
        # TRUE RANGE / ATR
        # ----------------------------------------------------

        previous_close = data["close"].shift(1)

        tr_components = pd.concat(
            [
                data["high"] - data["low"],
                (data["high"] - previous_close).abs(),
                (data["low"] - previous_close).abs()
            ],
            axis=1
        )

        data["true_range"] = tr_components.max(axis=1)

        data["atr_14"] = (
            data["true_range"]
            .rolling(14)
            .mean()
        )

        data["atr_28"] = (
            data["true_range"]
            .rolling(28)
            .mean()
        )

        # ----------------------------------------------------
        # ATR NORMALIZED VOLATILITY
        # ----------------------------------------------------

        data["atr_pct"] = (
            data["atr_14"] /
            (data["close"].abs() + 1e-12)
        )

        # ----------------------------------------------------
        # RSI
        # ----------------------------------------------------

        delta = data["close"].diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()

        rs = avg_gain / (avg_loss + 1e-12)

        data["rsi_14"] = (
            100 -
            (100 / (1 + rs))
        )

        # ----------------------------------------------------
        # MOVING AVERAGES
        # ----------------------------------------------------

        data["sma_20"] = (
            data["close"].rolling(20).mean()
        )

        data["sma_50"] = (
            data["close"].rolling(50).mean()
        )

        data["sma_100"] = (
            data["close"].rolling(100).mean()
        )

        data["ema_12"] = (
            data["close"].ewm(
                span=12,
                adjust=False
            ).mean()
        )

        data["ema_26"] = (
            data["close"].ewm(
                span=26,
                adjust=False
            ).mean()
        )

        # ----------------------------------------------------
        # TREND FEATURES
        # ----------------------------------------------------

        data["price_vs_sma20"] = (
            data["close"] /
            (data["sma_20"] + 1e-12)
            - 1
        )

        data["price_vs_sma50"] = (
            data["close"] /
            (data["sma_50"] + 1e-12)
            - 1
        )

        data["price_vs_sma100"] = (
            data["close"] /
            (data["sma_100"] + 1e-12)
            - 1
        )

        data["ema_spread"] = (
            data["ema_12"] -
            data["ema_26"]
        ) / (data["close"] + 1e-12)

        # ----------------------------------------------------
        # MACD
        # ----------------------------------------------------

        data["macd"] = (
            data["ema_12"] -
            data["ema_26"]
        )

        data["macd_signal"] = (
            data["macd"]
            .ewm(span=9, adjust=False)
            .mean()
        )

        data["macd_hist"] = (
            data["macd"] -
            data["macd_signal"]
        )

        # ----------------------------------------------------
        # BOLLINGER BANDS
        # ----------------------------------------------------

        bb_mid = (
            data["close"]
            .rolling(20)
            .mean()
        )

        bb_std = (
            data["close"]
            .rolling(20)
            .std()
        )

        data["bb_upper"] = (
            bb_mid + 2 * bb_std
        )

        data["bb_lower"] = (
            bb_mid - 2 * bb_std
        )

        data["bb_width"] = (
            data["bb_upper"] -
            data["bb_lower"]
        ) / (bb_mid.abs() + 1e-12)

        data["bb_position"] = (
            data["close"] -
            data["bb_lower"]
        ) / (
            data["bb_upper"] -
            data["bb_lower"] +
            1e-12
        )

        # ----------------------------------------------------
        # CANDLE STRUCTURE
        # ----------------------------------------------------

        candle_range = (
            data["high"] -
            data["low"]
        )

        data["candle_body"] = (
            data["close"] -
            data["open"]
        )

        data["body_ratio"] = (
            data["candle_body"].abs() /
            (candle_range + 1e-12)
        )

        data["upper_wick"] = (
            data["high"] -
            data[["open", "close"]].max(axis=1)
        )

        data["lower_wick"] = (
            data[["open", "close"]].min(axis=1) -
            data["low"]
        )

        data["range_pct"] = (
            candle_range /
            (data["close"].abs() + 1e-12)
        )

        # ----------------------------------------------------
        # VOLUME FEATURES
        # ----------------------------------------------------

        data["volume_change"] = (
            data["tick_volume"]
            .pct_change()
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

        volume_mean = (
            data["tick_volume"]
            .rolling(20)
            .mean()
        )

        data["volume_ratio"] = (
            data["tick_volume"] /
            (volume_mean + 1e-12)
        )

        # ----------------------------------------------------
        # MOMENTUM
        # ----------------------------------------------------

        data["momentum_5"] = (
            data["close"] -
            data["close"].shift(5)
        ) / (
            data["atr_14"] + 1e-12
        )

        data["momentum_10"] = (
            data["close"] -
            data["close"].shift(10)
        ) / (
            data["atr_14"] + 1e-12
        )

        # ----------------------------------------------------
        # ROLLING VOLATILITY
        # ----------------------------------------------------

        data["volatility_10"] = (
            data["return_1"]
            .rolling(10)
            .std()
        )

        data["volatility_30"] = (
            data["return_1"]
            .rolling(30)
            .std()
        )

        # ----------------------------------------------------
        # TIME FEATURES
        # ----------------------------------------------------

        if isinstance(data.index, pd.DatetimeIndex):

            hour = data.index.hour
            dow = data.index.dayofweek

            data["hour_sin"] = np.sin(
                2 * np.pi * hour / 24
            )

            data["hour_cos"] = np.cos(
                2 * np.pi * hour / 24
            )

            data["dow_sin"] = np.sin(
                2 * np.pi * dow / 7
            )

            data["dow_cos"] = np.cos(
                2 * np.pi * dow / 7
            )

        # ----------------------------------------------------
        # FUTURE TARGET
        # ----------------------------------------------------

        horizon = int(
            config.get(
                "target_horizon_bars",
                5
            )
        )

        future_close = (
            data["close"].shift(-horizon)
        )

        future_return = (
            future_close /
            (data["close"] + 1e-12)
            - 1
        )

        data["future_return"] = future_return

        # Dynamic threshold based on volatility.
        #
        # This avoids treating tiny random movements as
        # meaningful trading signals.
        dynamic_threshold = (
            data["atr_pct"] *
            float(
                config.get(
                    "target_atr_multiplier",
                    0.50
                )
            )
        )

        data["target"] = np.select(
            [
                future_return >
                dynamic_threshold,

                future_return <
                -dynamic_threshold
            ],
            [
                1,   # BUY
                2    # SELL
            ],
            default=0  # HOLD
        )

        # ----------------------------------------------------
        # CLEANUP
        # ----------------------------------------------------

        data.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        data.dropna(inplace=True)

        return data


# ============================================================
# FEATURE LIST
# ============================================================

MODEL_FEATURES = [
    "return_1",
    "return_3",
    "return_5",
    "return_10",

    "atr_14",
    "atr_28",
    "atr_pct",

    "rsi_14",

    "price_vs_sma20",
    "price_vs_sma50",
    "price_vs_sma100",

    "ema_spread",

    "macd",
    "macd_signal",
    "macd_hist",

    "bb_width",
    "bb_position",

    "body_ratio",
    "upper_wick",
    "lower_wick",
    "range_pct",

    "volume_change",
    "volume_ratio",

    "momentum_5",
    "momentum_10",

    "volatility_10",
    "volatility_30",

    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos"
]


def prepare_ml_data(df):
    """
    Final validation layer before data enters the ML pipeline.
    """

    if df is None or df.empty:
        return pd.DataFrame()

    missing = [
        feature
        for feature in MODEL_FEATURES
        if feature not in df.columns
    ]

    if missing:
        logger.error(
            f"ML feature columns missing: {missing}"
        )
        return pd.DataFrame()

    required = MODEL_FEATURES + ["target"]

    result = df[required].copy()

    result.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    result.dropna(inplace=True)

    if len(result) < 500:
        logger.warning(
            f"Only {len(result)} usable ML rows available."
        )

    return result


# ============================================================
# DATA QUALITY CHECK
# ============================================================

def validate_market_data(df):
    """
    Basic integrity checks before training or inference.
    """

    if df is None or df.empty:
        return False, "No market data available."

    if not isinstance(df.index, pd.DatetimeIndex):
        return False, "Market data index is not datetime."

    if len(df) < 200:
        return False, "Insufficient market history."

    if df.index.has_duplicates:
        return False, "Duplicate timestamps detected."

    if not df.index.is_monotonic_increasing:
        return False, "Market data is not chronological."

    for column in [
        "open",
        "high",
        "low",
        "close"
    ]:
        if column not in df.columns:
            return False, f"Missing column: {column}"

        if not np.isfinite(
            df[column].astype(float)
        ).all():
            return False, f"Invalid values in {column}."

    return True, "Market data validated successfully."


# ============================================================
# END OF PART 2
# ============================================================
# ============================================================
# PART 3 — LSTM + TRANSFORMER DEEP LEARNING ENGINE
# ============================================================

class SequenceDataset(Dataset):
    """
    Creates chronological sequences for time-series models.

    Each sample contains:
        [t-seq_length ... t-1] -> target at t

    No random shuffling is used because this is time-series data.
    """

    def __init__(self, X, y, sequence_length):
        self.X = torch.tensor(
            np.asarray(X),
            dtype=torch.float32
        )

        self.y = torch.tensor(
            np.asarray(y),
            dtype=torch.long
        )

        self.sequence_length = int(sequence_length)

    def __len__(self):
        return max(
            0,
            len(self.X) - self.sequence_length
        )

    def __getitem__(self, index):
        end = index + self.sequence_length

        sequence = self.X[index:end]
        target = self.y[end]

        return sequence, target


# ============================================================
# LSTM MODEL
# ============================================================

class LSTMModel(nn.Module):
    """
    Bidirectional LSTM with:
        - stacked recurrent layers
        - dropout
        - layer normalization
        - dense classification head

    Outputs:
        0 = HOLD
        1 = BUY
        2 = SELL
    """

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=3,
        dropout=0.25
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )

        self.norm = nn.LayerNorm(
            hidden_size * 2
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_size // 2, 3)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        output = self.norm(output)

        # Temporal attention
        attention_scores = self.attention(output)

        attention_weights = torch.softmax(
            attention_scores,
            dim=1
        )

        context = torch.sum(
            output * attention_weights,
            dim=1
        )

        return self.classifier(context)


# ============================================================
# TRANSFORMER POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_length=2048
    ):
        super().__init__()

        position = torch.arange(
            max_length,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32
            )
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(
            max_length,
            d_model
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer(
            "pe",
            pe
        )

    def forward(self, x):

        return x + self.pe[
            :, :x.size(1), :
        ]


# ============================================================
# TRANSFORMER MODEL
# ============================================================

class TransformerModel(nn.Module):
    """
    Transformer encoder for financial time-series classification.

    The architecture learns relationships between different
    historical bars instead of relying only on recurrence.
    """

    def __init__(
        self,
        input_size,
        d_model=128,
        n_heads=8,
        num_layers=4,
        dropout=0.20
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        self.input_projection = nn.Sequential(
            nn.Linear(
                input_size,
                d_model
            ),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

        self.position = PositionalEncoding(
            d_model=d_model,
            max_length=2048
        )

        encoder_layer = (
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.final_norm = nn.LayerNorm(
            d_model
        )

        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(d_model // 2, 3)
        )

    def forward(self, x):

        x = self.input_projection(x)

        x = self.position(x)

        encoded = self.encoder(x)

        encoded = self.final_norm(
            encoded
        )

        scores = self.attention_pool(
            encoded
        )

        weights = torch.softmax(
            scores,
            dim=1
        )

        context = torch.sum(
            encoded * weights,
            dim=1
        )

        return self.classifier(
            context
        )


# ============================================================
# TRAINING UTILITIES
# ============================================================

class EarlyStopping:
    """
    Stops training when validation loss stops improving.
    """

    def __init__(
        self,
        patience=7,
        min_delta=1e-4
    ):
        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0

    def update(self, validation_loss):

        if validation_loss < (
            self.best_loss - self.min_delta
        ):
            self.best_loss = validation_loss
            self.counter = 0

            return False

        self.counter += 1

        return self.counter >= self.patience


# ============================================================
# MODEL TRAINER
# ============================================================

class DeepLearningTrainer:

    def __init__(
        self,
        model,
        learning_rate=0.0005,
        weight_decay=1e-4
    ):

        self.model = model.to(DEVICE)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = None

    def create_scheduler(
        self,
        total_steps
    ):

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, total_steps)
        )

    def train_epoch(
        self,
        loader,
        criterion
    ):

        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(
                DEVICE,
                non_blocking=True
            )

            y_batch = y_batch.to(
                DEVICE,
                non_blocking=True
            )

            self.optimizer.zero_grad(
                set_to_none=True
            )

            logits = self.model(
                X_batch
            )

            loss = criterion(
                logits,
                y_batch
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            )

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += (
                loss.item() *
                len(y_batch)
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            total_correct += (
                predictions == y_batch
            ).sum().item()

            total_samples += len(
                y_batch
            )

        if total_samples == 0:
            return 0.0, 0.0

        return (
            total_loss / total_samples,
            total_correct / total_samples
        )

    @torch.no_grad()
    def evaluate(
        self,
        loader,
        criterion
    ):

        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(
                DEVICE,
                non_blocking=True
            )

            y_batch = y_batch.to(
                DEVICE,
                non_blocking=True
            )

            logits = self.model(
                X_batch
            )

            loss = criterion(
                logits,
                y_batch
            )

            total_loss += (
                loss.item() *
                len(y_batch)
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            total_correct += (
                predictions == y_batch
            ).sum().item()

            total_samples += len(
                y_batch
            )

        if total_samples == 0:
            return 0.0, 0.0

        return (
            total_loss / total_samples,
            total_correct / total_samples
        )


# ============================================================
# CLASS WEIGHT CALCULATION
# ============================================================

def calculate_class_weights(y):
    """
    Financial datasets frequently contain many HOLD labels.

    Class weighting prevents the model from simply learning:

        HOLD → HOLD → HOLD → HOLD

    and calling that a successful model.
    """

    y = np.asarray(y)

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    weights = np.ones(3)

    total = len(y)
    n_classes = max(
        1,
        len(classes)
    )

    for cls, count in zip(
        classes,
        counts
    ):

        if count > 0:
            weights[int(cls)] = (
                total /
                (n_classes * count)
            )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# ============================================================

def chronological_split(
    df,
    train_ratio=0.70,
    validation_ratio=0.15
):
    """
    NEVER randomly shuffle financial time-series data.

    Example:

        70% → training
        15% → validation
        15% → untouched test
    """

    if len(df) < 1000:
        raise ValueError(
            "Not enough data for a reliable "
            "chronological split."
        )

    n = len(df)

    train_end = int(
        n * train_ratio
    )

    validation_end = int(
        n *
        (
            train_ratio +
            validation_ratio
        )
    )

    train = df.iloc[
        :train_end
    ].copy()

    validation = df.iloc[
        train_end:validation_end
    ].copy()

    test = df.iloc[
        validation_end:
    ].copy()

    return train, validation, test


# ============================================================
# DEEP LEARNING DATA PREPARATION
# ============================================================

def create_sequence_loaders(
    train_df,
    validation_df,
    test_df,
    scaler,
    sequence_length,
    batch_size=128
):

    train_X = scaler.fit_transform(
        train_df[MODEL_FEATURES].values
    )

    validation_X = scaler.transform(
        validation_df[MODEL_FEATURES].values
    )

    test_X = scaler.transform(
        test_df[MODEL_FEATURES].values
    )

    train_y = train_df[
        "target"
    ].values

    validation_y = validation_df[
        "target"
    ].values

    test_y = test_df[
        "target"
    ].values

    train_dataset = SequenceDataset(
        train_X,
        train_y,
        sequence_length
    )

    validation_dataset = SequenceDataset(
        validation_X,
        validation_y,
        sequence_length
    )

    test_dataset = SequenceDataset(
        test_X,
        test_y,
        sequence_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        validation_loader,
        test_loader
    )


# ============================================================
# DEEP MODEL TRAINING
# ============================================================

def train_deep_model(
    model,
    train_loader,
    validation_loader,
    class_weights,
    epochs=30,
    learning_rate=0.0005,
    callback=None
):

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    trainer = DeepLearningTrainer(
        model,
        learning_rate=learning_rate
    )

    total_steps = (
        max(1, len(train_loader))
        * epochs
    )

    trainer.create_scheduler(
        total_steps
    )

    early_stopper = EarlyStopping(
        patience=7
    )

    best_state = None
    best_val_loss = float("inf")

    history = []

    for epoch in range(
        1,
        epochs + 1
    ):

        train_loss, train_acc = (
            trainer.train_epoch(
                train_loader,
                criterion
            )
        )

        val_loss, val_acc = (
            trainer.evaluate(
                validation_loader,
                criterion
            )
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc
            }
        )

        if callback:

            callback(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Train Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.5f} | "
                f"Val Acc: {val_acc:.3f}"
            )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

        if early_stopper.update(
            val_loss
        ):
            if callback:
                callback(
                    "Early stopping triggered."
                )
            break

    if best_state is not None:

        model.load_state_dict(
            best_state
        )

    return history


# ============================================================
# END OF PART 3
# ============================================================
# ============================================================
# PART 4 — ML ENSEMBLE + INFERENCE + MODEL PERSISTENCE
# ============================================================

class EnsembleModel:
    """
    Combines:
        1. LSTM
        2. Transformer
        3. Gradient Boosting

    The ensemble produces:

        HOLD probability
        BUY probability
        SELL probability

    It also tracks model agreement and confidence.

    IMPORTANT:
    A high probability is NOT automatically considered
    a profitable trading signal. Later parts will apply
    market regime, spread, execution and risk filters.
    """

    def __init__(
        self,
        symbol,
        sequence_length=None
    ):

        self.symbol = symbol

        self.sequence_length = (
            sequence_length
            or int(
                config.get(
                    "seq_length",
                    64
                )
            )
        )

        self.feature_names = list(
            MODEL_FEATURES
        )

        self.input_size = len(
            self.feature_names
        )

        self.lstm = LSTMModel(
            input_size=self.input_size,
            hidden_size=128,
            num_layers=3,
            dropout=0.25
        ).to(DEVICE)

        self.transformer = TransformerModel(
            input_size=self.input_size,
            d_model=128,
            n_heads=8,
            num_layers=4,
            dropout=0.20
        ).to(DEVICE)

        self.gbm = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.10,
            random_state=42
        )

        self.scaler = StandardScaler()

        self.lstm_weight = 0.40
        self.transformer_weight = 0.40
        self.gbm_weight = 0.20

        self.is_trained = False

        self.training_metadata = {}

        self.last_prediction = None

    # --------------------------------------------------------
    # WEIGHT NORMALIZATION
    # --------------------------------------------------------

    def normalized_weights(self):

        weights = np.array(
            [
                self.lstm_weight,
                self.transformer_weight,
                self.gbm_weight
            ],
            dtype=np.float64
        )

        total = weights.sum()

        if total <= 0:
            return np.array(
                [1 / 3, 1 / 3, 1 / 3]
            )

        return weights / total

    # --------------------------------------------------------
    # PREPARE SCALER
    # --------------------------------------------------------

    def fit_scaler(self, train_df):

        X = train_df[
            self.feature_names
        ].values

        self.scaler.fit(X)

    # --------------------------------------------------------
    # TRAIN GBM
    # --------------------------------------------------------

    def train_gbm(
        self,
        train_df
    ):

        X = self.scaler.transform(
            train_df[
                self.feature_names
            ].values
        )

        y = train_df[
            "target"
        ].values.astype(int)

        self.gbm.fit(
            X,
            y
        )

    # --------------------------------------------------------
    # TRAIN COMPLETE ENSEMBLE
    # --------------------------------------------------------

    def train(
        self,
        df,
        epochs=30,
        batch_size=128,
        callback=None
    ):

        if df is None or df.empty:
            raise ValueError(
                "Cannot train ensemble on empty data."
            )

        prepared = prepare_ml_data(df)

        if prepared.empty:
            raise ValueError(
                "No usable ML data available."
            )

        train_df, validation_df, test_df = (
            chronological_split(
                prepared
            )
        )

        if len(train_df) <= self.sequence_length:
            raise ValueError(
                "Training set is too small for "
                "the selected sequence length."
            )

        # ----------------------------------------------------
        # Fit scaler ONLY on training data.
        # ----------------------------------------------------

        self.fit_scaler(
            train_df
        )

        # ----------------------------------------------------
        # Build chronological sequence loaders.
        # ----------------------------------------------------

        (
            train_loader,
            validation_loader,
            test_loader
        ) = create_sequence_loaders(
            train_df,
            validation_df,
            test_df,
            self.scaler,
            self.sequence_length,
            batch_size=batch_size
        )

        # ----------------------------------------------------
        # Class weights from training set.
        # ----------------------------------------------------

        class_weights = (
            calculate_class_weights(
                train_df["target"].values
            )
        )

        # ----------------------------------------------------
        # LSTM
        # ----------------------------------------------------

        if callback:
            callback(
                f"[{self.symbol}] "
                "Training LSTM..."
            )

        lstm_history = train_deep_model(
            self.lstm,
            train_loader,
            validation_loader,
            class_weights,
            epochs=epochs,
            learning_rate=0.0005,
            callback=callback
        )

        # ----------------------------------------------------
        # Transformer
        # ----------------------------------------------------

        if callback:
            callback(
                f"[{self.symbol}] "
                "Training Transformer..."
            )

        transformer_history = train_deep_model(
            self.transformer,
            train_loader,
            validation_loader,
            class_weights,
            epochs=epochs,
            learning_rate=0.0005,
            callback=callback
        )

        # ----------------------------------------------------
        # Gradient Boosting
        # ----------------------------------------------------

        if callback:
            callback(
                f"[{self.symbol}] "
                "Training Gradient Boosting..."
            )

        self.train_gbm(
            train_df
        )

        # ----------------------------------------------------
        # Test set evaluation
        # ----------------------------------------------------

        test_lstm = self.evaluate_deep_model(
            self.lstm,
            test_loader
        )

        test_transformer = (
            self.evaluate_deep_model(
                self.transformer,
                test_loader
            )
        )

        test_gbm = self.evaluate_gbm(
            test_df
        )

        self.training_metadata = {
            "symbol": self.symbol,
            "features": self.feature_names,
            "sequence_length": self.sequence_length,
            "train_rows": len(train_df),
            "validation_rows": len(validation_df),
            "test_rows": len(test_df),
            "lstm_test_accuracy": test_lstm,
            "transformer_test_accuracy": test_transformer,
            "gbm_test_accuracy": test_gbm,
            "trained_at": datetime.datetime.now().isoformat()
        }

        self.is_trained = True

        self.save()

        if callback:
            callback(
                f"[{self.symbol}] "
                "Ensemble training completed."
            )

        return self.training_metadata

    # --------------------------------------------------------
    # DEEP MODEL EVALUATION
    # --------------------------------------------------------

    @torch.no_grad()
    def evaluate_deep_model(
        self,
        model,
        loader
    ):

        model.eval()

        correct = 0
        total = 0

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(
                DEVICE
            )

            y_batch = y_batch.to(
                DEVICE
            )

            logits = model(
                X_batch
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == y_batch
            ).sum().item()

            total += len(
                y_batch
            )

        if total == 0:
            return 0.0

        return correct / total

    # --------------------------------------------------------
    # GBM EVALUATION
    # --------------------------------------------------------

    def evaluate_gbm(
        self,
        test_df
    ):

        if test_df.empty:
            return 0.0

        X = self.scaler.transform(
            test_df[
                self.feature_names
            ].values
        )

        y = test_df[
            "target"
        ].values.astype(int)

        predictions = self.gbm.predict(
            X
        )

        return float(
            np.mean(
                predictions == y
            )
        )

    # --------------------------------------------------------
    # DEEP MODEL PROBABILITIES
    # --------------------------------------------------------

    @torch.no_grad()
    def _deep_probabilities(
        self,
        model,
        sequence
    ):

        model.eval()

        tensor = torch.tensor(
            sequence,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        logits = model(
            tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        return probabilities[
            0
        ].detach().cpu().numpy()

    # --------------------------------------------------------
    # GBM PROBABILITIES
    # --------------------------------------------------------

    def _gbm_probabilities(
        self,
        latest_features
    ):

        raw = self.gbm.predict_proba(
            latest_features.reshape(
                1,
                -1
            )
        )[0]

        result = np.zeros(
            3,
            dtype=np.float64
        )

        for class_id, probability in zip(
            self.gbm.classes_,
            raw
        ):

            class_id = int(
                class_id
            )

            if 0 <= class_id <= 2:
                result[class_id] = (
                    probability
                )

        return result

    # --------------------------------------------------------
    # ENSEMBLE PREDICTION
    # --------------------------------------------------------

    def predict(
        self,
        df
    ):

        if not self.is_trained:
            raise RuntimeError(
                "Model has not been trained."
            )

        if df is None or df.empty:
            raise ValueError(
                "Prediction data is empty."
            )

        missing = [
            feature
            for feature in self.feature_names
            if feature not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        if len(df) < self.sequence_length:
            raise ValueError(
                "Not enough bars for inference."
            )

        X = self.scaler.transform(
            df[
                self.feature_names
            ].values
        )

        sequence = X[
            -self.sequence_length:
        ]

        lstm_probs = (
            self._deep_probabilities(
                self.lstm,
                sequence
            )
        )

        transformer_probs = (
            self._deep_probabilities(
                self.transformer,
                sequence
            )
        )

        gbm_probs = (
            self._gbm_probabilities(
                sequence[-1]
            )
        )

        weights = (
            self.normalized_weights()
        )

        ensemble = (
            lstm_probs * weights[0] +
            transformer_probs * weights[1] +
            gbm_probs * weights[2]
        )

        ensemble = np.asarray(
            ensemble,
            dtype=np.float64
        )

        ensemble /= (
            ensemble.sum() + 1e-12
        )

        action_id = int(
            np.argmax(
                ensemble
            )
        )

        labels = [
            "HOLD",
            "BUY",
            "SELL"
        ]

        signal = labels[
            action_id
        ]

        confidence = float(
            ensemble[action_id]
        )

        # ----------------------------------------------------
        # Model agreement
        # ----------------------------------------------------

        individual_actions = [
            int(np.argmax(lstm_probs)),
            int(np.argmax(transformer_probs)),
            int(np.argmax(gbm_probs))
        ]

        agreement = (
            individual_actions.count(
                action_id
            ) / 3.0
        )

        result = {
            "symbol": self.symbol,
            "signal": signal,
            "action_id": action_id,
            "confidence": confidence,
            "agreement": agreement,

            "ensemble_probabilities": {
                "HOLD": float(ensemble[0]),
                "BUY": float(ensemble[1]),
                "SELL": float(ensemble[2])
            },

            "lstm_probabilities": {
                "HOLD": float(lstm_probs[0]),
                "BUY": float(lstm_probs[1]),
                "SELL": float(lstm_probs[2])
            },

            "transformer_probabilities": {
                "HOLD": float(transformer_probs[0]),
                "BUY": float(transformer_probs[1]),
                "SELL": float(transformer_probs[2])
            },

            "gbm_probabilities": {
                "HOLD": float(gbm_probs[0]),
                "BUY": float(gbm_probs[1]),
                "SELL": float(gbm_probs[2])
            },

            "timestamp": datetime.datetime.now().isoformat()
        }

        self.last_prediction = result

        return result

    # --------------------------------------------------------
    # MODEL SAVE
    # --------------------------------------------------------

    def save(self):

        model_dir = (
            MODELS_DIR /
            self.symbol
        )

        model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Deep models
        torch.save(
            self.lstm.state_dict(),
            model_dir / "lstm.pt"
        )

        torch.save(
            self.transformer.state_dict(),
            model_dir / "transformer.pt"
        )

        # GBM
        with open(
            model_dir / "gbm.pkl",
            "wb"
        ) as file:

            pickle.dump(
                self.gbm,
                file
            )

        # Scaler
        with open(
            model_dir / "scaler.pkl",
            "wb"
        ) as file:

            pickle.dump(
                self.scaler,
                file
            )

        # Metadata
        with open(
            model_dir / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.training_metadata,
                file,
                indent=4
            )

        logger.info(
            f"Saved ensemble model: {self.symbol}"
        )

    # --------------------------------------------------------
    # MODEL LOAD
    # --------------------------------------------------------

    def load(self):

        model_dir = (
            MODELS_DIR /
            self.symbol
        )

        required_files = [
            "lstm.pt",
            "transformer.pt",
            "gbm.pkl",
            "scaler.pkl"
        ]

        if not all(
            (model_dir / filename).exists()
            for filename in required_files
        ):
            return False

        try:

            self.lstm.load_state_dict(
                torch.load(
                    model_dir / "lstm.pt",
                    map_location=DEVICE
                )
            )

            self.transformer.load_state_dict(
                torch.load(
                    model_dir / "transformer.pt",
                    map_location=DEVICE
                )
            )

            with open(
                model_dir / "gbm.pkl",
                "rb"
            ) as file:

                self.gbm = pickle.load(
                    file
                )

            with open(
                model_dir / "scaler.pkl",
                "rb"
            ) as file:

                self.scaler = pickle.load(
                    file
                )

            metadata_path = (
                model_dir /
                "metadata.json"
            )

            if metadata_path.exists():

                with open(
                    metadata_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    self.training_metadata = (
                        json.load(file)
                    )

            self.lstm.eval()
            self.transformer.eval()

            self.is_trained = True

            logger.info(
                f"Loaded ensemble model: {self.symbol}"
            )

            return True

        except Exception as exc:

            logger.exception(
                f"Failed loading model "
                f"{self.symbol}: {exc}"
            )

            self.is_trained = False

            return False


# ============================================================
# MODEL REGISTRY
# ============================================================

class ModelRegistry:
    """
    Keeps one ensemble model per trading symbol.

    Example:

        EURUSD -> EnsembleModel
        GBPUSD -> EnsembleModel
        XAUUSD -> EnsembleModel
    """

    def __init__(self):

        self.models = {}

    def get(self, symbol):

        return self.models.get(
            symbol
        )

    def create(self, symbol):

        if symbol not in self.models:

            self.models[symbol] = (
                EnsembleModel(
                    symbol=symbol
                )
            )

        return self.models[symbol]

    def load_existing(
        self,
        symbol
    ):

        model = self.create(
            symbol
        )

        if model.load():
            return model

        return None

    def remove(self, symbol):

        if symbol in self.models:

            del self.models[
                symbol
            ]

    def symbols(self):

        return list(
            self.models.keys()
        )


# ============================================================
# SIGNAL QUALITY FILTER
# ============================================================

class SignalQualityFilter:
    """
    First layer of signal filtering.

    Later parts will add:
        - spread filtering
        - regime filtering
        - volatility filtering
        - RL policy
        - risk veto
        - execution checks
    """

    def __init__(
        self,
        min_confidence=None,
        min_agreement=0.66
    ):

        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(
                config.get(
                    "min_confidence",
                    0.70
                )
            ) / 100.0
        )

        self.min_agreement = (
            min_agreement
        )

    def evaluate(
        self,
        prediction
    ):

        if not prediction:

            return {
                "approved": False,
                "reason": "NO_PREDICTION"
            }

        signal = prediction.get(
            "signal",
            "HOLD"
        )

        confidence = float(
            prediction.get(
                "confidence",
                0.0
            )
        )

        agreement = float(
            prediction.get(
                "agreement",
                0.0
            )
        )

        if signal == "HOLD":

            return {
                "approved": False,
                "reason": "MODEL_SAYS_HOLD"
            }

        if confidence < (
            self.min_confidence
        ):

            return {
                "approved": False,
                "reason": "LOW_CONFIDENCE"
            }

        if agreement < (
            self.min_agreement
        ):

            return {
                "approved": False,
                "reason": "LOW_MODEL_AGREEMENT"
            }

        return {
            "approved": True,
            "reason": "SIGNAL_PASSED"
        }


# ============================================================
# END OF PART 4
# ============================================================
# ============================================================
# PART 5 — REINFORCEMENT LEARNING DECISION ENGINE
# ============================================================

class TradingStateBuilder:
    """
    Builds the state presented to the reinforcement-learning
    policy.

    The RL agent sees:
        - technical / market features
        - ensemble probabilities
        - model confidence
        - model agreement
        - current position
        - unrealized PnL
        - volatility
        - spread information
    """

    def __init__(self, feature_names=None):

        self.feature_names = (
            feature_names
            or MODEL_FEATURES
        )

    def build(
        self,
        market_row,
        ensemble_prediction=None,
        position=0,
        unrealized_pnl=0.0,
        spread_normalized=0.0
    ):

        state = []

        # ----------------------------------------------------
        # MARKET FEATURES
        # ----------------------------------------------------

        for feature in self.feature_names:

            value = market_row.get(
                feature,
                0.0
            )

            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0

            if not np.isfinite(value):
                value = 0.0

            state.append(value)

        # ----------------------------------------------------
        # ENSEMBLE INFORMATION
        # ----------------------------------------------------

        if ensemble_prediction:

            probs = ensemble_prediction.get(
                "ensemble_probabilities",
                {}
            )

            state.extend(
                [
                    float(
                        probs.get(
                            "HOLD",
                            0.0
                        )
                    ),
                    float(
                        probs.get(
                            "BUY",
                            0.0
                        )
                    ),
                    float(
                        probs.get(
                            "SELL",
                            0.0
                        )
                    ),
                    float(
                        ensemble_prediction.get(
                            "confidence",
                            0.0
                        )
                    ),
                    float(
                        ensemble_prediction.get(
                            "agreement",
                            0.0
                        )
                    )
                ]
            )

        else:

            state.extend(
                [0.0] * 5
            )

        # ----------------------------------------------------
        # POSITION / ACCOUNT STATE
        # ----------------------------------------------------

        state.extend(
            [
                float(position),
                float(unrealized_pnl),
                float(spread_normalized)
            ]
        )

        return np.asarray(
            state,
            dtype=np.float32
        )


# ============================================================
# RL TRADING ENVIRONMENT
# ============================================================

class RLTradingEnvironment:
    """
    Offline historical trading environment.

    Actions:

        0 = HOLD / remain flat
        1 = BUY / long
        2 = SELL / short

    The environment is intentionally independent of MT5 live
    execution. RL training happens against historical data.
    """

    ACTION_HOLD = 0
    ACTION_BUY = 1
    ACTION_SELL = 2

    def __init__(
        self,
        df,
        initial_balance=10000.0,
        spread_cost=0.0,
        commission_cost=0.0,
        sequence_length=64
    ):

        if df is None or df.empty:
            raise ValueError(
                "RL environment requires market data."
            )

        self.df = df.reset_index(
            drop=False
        ).copy()

        self.initial_balance = float(
            initial_balance
        )

        self.spread_cost = float(
            spread_cost
        )

        self.commission_cost = float(
            commission_cost
        )

        self.sequence_length = int(
            sequence_length
        )

        self.state_builder = (
            TradingStateBuilder()
        )

        self.reset()

    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    def reset(
        self,
        start_index=None
    ):

        minimum_start = max(
            self.sequence_length,
            1
        )

        if start_index is None:

            self.current_index = (
                minimum_start
            )

        else:

            self.current_index = max(
                minimum_start,
                int(start_index)
            )

        self.balance = (
            self.initial_balance
        )

        self.equity = (
            self.initial_balance
        )

        self.position = 0

        self.entry_price = 0.0

        self.previous_equity = (
            self.initial_balance
        )

        self.total_trades = 0

        self.winning_trades = 0

        self.losing_trades = 0

        self.done = False

        self.max_equity = (
            self.initial_balance
        )

        self.max_drawdown = 0.0

        return self.get_state()

    # --------------------------------------------------------
    # CURRENT PRICE
    # --------------------------------------------------------

    def current_price(self):

        return float(
            self.df.iloc[
                self.current_index
            ]["close"]
        )

    # --------------------------------------------------------
    # STATE
    # --------------------------------------------------------

    def get_state(self):

        row = self.df.iloc[
            self.current_index
        ]

        unrealized = 0.0

        price = float(
            row["close"]
        )

        if self.position == 1:

            unrealized = (
                price -
                self.entry_price
            )

        elif self.position == -1:

            unrealized = (
                self.entry_price -
                price
            )

        ensemble_stub = {
            "ensemble_probabilities": {
                "HOLD": 0.0,
                "BUY": 0.0,
                "SELL": 0.0
            },
            "confidence": 0.0,
            "agreement": 0.0
        }

        return self.state_builder.build(
            row,
            ensemble_prediction=ensemble_stub,
            position=self.position,
            unrealized_pnl=unrealized,
            spread_normalized=self.spread_cost
        )

    # --------------------------------------------------------
    # POSITION CLOSE
    # --------------------------------------------------------

    def _close_position(
        self,
        price
    ):

        if self.position == 0:
            return 0.0

        if self.position == 1:

            pnl = (
                price -
                self.entry_price
            )

        else:

            pnl = (
                self.entry_price -
                price
            )

        pnl -= self.spread_cost
        pnl -= self.commission_cost

        self.balance += pnl

        self.total_trades += 1

        if pnl > 0:

            self.winning_trades += 1

        elif pnl < 0:

            self.losing_trades += 1

        self.position = 0
        self.entry_price = 0.0

        return pnl

    # --------------------------------------------------------
    # OPEN POSITION
    # --------------------------------------------------------

    def _open_position(
        self,
        direction,
        price
    ):

        self.position = int(
            direction
        )

        self.entry_price = float(
            price
        )

        self.balance -= (
            self.spread_cost
        )

    # --------------------------------------------------------
    # STEP
    # --------------------------------------------------------

    def step(
        self,
        action
    ):

        if self.done:

            return (
                self.get_state(),
                0.0,
                True,
                self.info()
            )

        action = int(action)

        if action not in (
            self.ACTION_HOLD,
            self.ACTION_BUY,
            self.ACTION_SELL
        ):

            action = self.ACTION_HOLD

        current_price = (
            self.current_price()
        )

        reward = 0.0

        # ----------------------------------------------------
        # ACTION LOGIC
        # ----------------------------------------------------

        if action == self.ACTION_HOLD:

            pass

        elif action == self.ACTION_BUY:

            if self.position == -1:

                reward += (
                    self._close_position(
                        current_price
                    )
                )

            if self.position == 0:

                self._open_position(
                    1,
                    current_price
                )

        elif action == self.ACTION_SELL:

            if self.position == 1:

                reward += (
                    self._close_position(
                        current_price
                    )
                )

            if self.position == 0:

                self._open_position(
                    -1,
                    current_price
                )

        # ----------------------------------------------------
        # MOVE FORWARD ONE BAR
        # ----------------------------------------------------

        self.current_index += 1

        if self.current_index >= (
            len(self.df) - 1
        ):

            self.done = True

            # Force-close any remaining position.
            if self.position != 0:

                final_price = float(
                    self.df.iloc[
                        self.current_index
                    ]["close"]
                )

                reward += (
                    self._close_position(
                        final_price
                    )
                )

        # ----------------------------------------------------
        # EQUITY
        # ----------------------------------------------------

        next_price = float(
            self.df.iloc[
                min(
                    self.current_index,
                    len(self.df) - 1
                )
            ]["close"]
        )

        unrealized = 0.0

        if self.position == 1:

            unrealized = (
                next_price -
                self.entry_price
            )

        elif self.position == -1:

            unrealized = (
                self.entry_price -
                next_price
            )

        self.equity = (
            self.balance +
            unrealized
        )

        # Reward is based on change in equity.
        equity_change = (
            self.equity -
            self.previous_equity
        )

        reward += equity_change

        self.previous_equity = (
            self.equity
        )

        # ----------------------------------------------------
        # DRAW DOWN
        # ----------------------------------------------------

        self.max_equity = max(
            self.max_equity,
            self.equity
        )

        drawdown = (
            self.max_equity -
            self.equity
        ) / (
            self.max_equity +
            1e-12
        )

        self.max_drawdown = max(
            self.max_drawdown,
            drawdown
        )

        # Small penalty for excessive drawdown.
        reward -= (
            drawdown *
            self.initial_balance *
            0.01
        )

        return (
            self.get_state(),
            float(reward),
            self.done,
            self.info()
        )

    # --------------------------------------------------------
    # ENVIRONMENT INFORMATION
    # --------------------------------------------------------

    def info(self):

        win_rate = 0.0

        if self.total_trades > 0:

            win_rate = (
                self.winning_trades /
                self.total_trades
            )

        return {
            "balance": float(
                self.balance
            ),
            "equity": float(
                self.equity
            ),
            "position": int(
                self.position
            ),
            "total_trades": int(
                self.total_trades
            ),
            "winning_trades": int(
                self.winning_trades
            ),
            "losing_trades": int(
                self.losing_trades
            ),
            "win_rate": float(
                win_rate
            ),
            "max_drawdown": float(
                self.max_drawdown
            ),
            "index": int(
                self.current_index
            )
        }


# ============================================================
# RL ACTOR-CRITIC NETWORK
# ============================================================

class ActorCriticNetwork(nn.Module):
    """
    PPO-compatible Actor-Critic neural network.

    Actor:
        estimates probabilities of HOLD / BUY / SELL

    Critic:
        estimates expected state value.
    """

    def __init__(
        self,
        state_size,
        hidden_size=256,
        action_size=3
    ):

        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(
                state_size,
                hidden_size
            ),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),

            nn.Linear(
                hidden_size,
                hidden_size
            ),
            nn.Tanh(),

            nn.Linear(
                hidden_size,
                hidden_size // 2
            ),
            nn.Tanh()
        )

        self.actor = nn.Linear(
            hidden_size // 2,
            action_size
        )

        self.critic = nn.Linear(
            hidden_size // 2,
            1
        )

    def forward(self, state):

        features = self.shared(
            state
        )

        logits = self.actor(
            features
        )

        value = self.critic(
            features
        )

        return logits, value


# ============================================================
# PPO MEMORY
# ============================================================

class PPOMemory:

    def __init__(self):

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def clear(self):

        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def __len__(self):

        return len(
            self.states
        )


# ============================================================
# PPO AGENT
# ============================================================

class PPOAgent:

    def __init__(
        self,
        state_size,
        action_size=3,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.20,
        entropy_coefficient=0.01,
        value_coefficient=0.50
    ):

        self.state_size = int(
            state_size
        )

        self.action_size = int(
            action_size
        )

        self.gamma = float(
            gamma
        )

        self.gae_lambda = float(
            gae_lambda
        )

        self.clip_ratio = float(
            clip_ratio
        )

        self.entropy_coefficient = float(
            entropy_coefficient
        )

        self.value_coefficient = float(
            value_coefficient
        )

        self.network = (
            ActorCriticNetwork(
                state_size=self.state_size,
                action_size=self.action_size
            ).to(DEVICE)
        )

        self.optimizer = optim.AdamW(
            self.network.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )

        self.memory = PPOMemory()

    # --------------------------------------------------------
    # ACTION SELECTION
    # --------------------------------------------------------

    def select_action(
        self,
        state,
        deterministic=False
    ):

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        with torch.no_grad():

            logits, value = (
                self.network(
                    state_tensor
                )
            )

            distribution = (
                torch.distributions.Categorical(
                    logits=logits
                )
            )

            if deterministic:

                action = torch.argmax(
                    logits,
                    dim=-1
                )

            else:

                action = (
                    distribution.sample()
                )

            log_probability = (
                distribution.log_prob(
                    action
                )
            )

            probabilities = (
                torch.softmax(
                    logits,
                    dim=-1
                )
            )

        return (
            int(action.item()),
            float(
                log_probability.item()
            ),
            float(
                value.item()
            ),
            probabilities[
                0
            ].cpu().numpy()
        )

    # --------------------------------------------------------
    # STORE EXPERIENCE
    # --------------------------------------------------------

    def remember(
        self,
        state,
        action,
        log_probability,
        reward,
        done,
        value
    ):

        self.memory.states.append(
            np.asarray(
                state,
                dtype=np.float32
            )
        )

        self.memory.actions.append(
            int(action)
        )

        self.memory.log_probs.append(
            float(log_probability)
        )

        self.memory.rewards.append(
            float(reward)
        )

        self.memory.dones.append(
            bool(done)
        )

        self.memory.values.append(
            float(value)
        )

    # --------------------------------------------------------
    # GAE ADVANTAGES
    # --------------------------------------------------------

    def compute_gae(
        self,
        last_value=0.0
    ):

        rewards = np.asarray(
            self.memory.rewards,
            dtype=np.float32
        )

        values = np.asarray(
            self.memory.values +
            [last_value],
            dtype=np.float32
        )

        dones = np.asarray(
            self.memory.dones,
            dtype=np.float32
        )

        advantages = np.zeros_like(
            rewards
        )

        gae = 0.0

        for t in reversed(
            range(len(rewards))
        ):

            non_terminal = (
                1.0 - dones[t]
            )

            delta = (
                rewards[t]
                + self.gamma
                * values[t + 1]
                * non_terminal
                - values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * non_terminal
                * gae
            )

            advantages[t] = gae

        returns = (
            advantages +
            values[:-1]
        )

        return (
            advantages,
            returns
        )

    # --------------------------------------------------------
    # PPO UPDATE
    # --------------------------------------------------------

    def update(
        self,
        epochs=6,
        minibatch_size=256
    ):

        if len(self.memory) == 0:
            return {}

        advantages, returns = (
            self.compute_gae()
        )

        states = torch.tensor(
            np.asarray(
                self.memory.states
            ),
            dtype=torch.float32,
            device=DEVICE
        )

        actions = torch.tensor(
            self.memory.actions,
            dtype=torch.long,
            device=DEVICE
        )

        old_log_probs = torch.tensor(
            self.memory.log_probs,
            dtype=torch.float32,
            device=DEVICE
        )

        advantages = torch.tensor(
            advantages,
            dtype=torch.float32,
            device=DEVICE
        )

        returns = torch.tensor(
            returns,
            dtype=torch.float32,
            device=DEVICE
        )

        # Normalize advantages.
        advantages = (
            advantages -
            advantages.mean()
        ) / (
            advantages.std() +
            1e-8
        )

        n = len(
            states
        )

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0
        }

        update_count = 0

        for _ in range(
            epochs
        ):

            indices = np.arange(
                n
            )

            np.random.shuffle(
                indices
            )

            for start in range(
                0,
                n,
                minibatch_size
            ):

                batch_indices = (
                    indices[
                        start:
                        start + minibatch_size
                    ]
                )

                idx = torch.tensor(
                    batch_indices,
                    dtype=torch.long,
                    device=DEVICE
                )

                batch_states = (
                    states[idx]
                )

                batch_actions = (
                    actions[idx]
                )

                batch_old_log_probs = (
                    old_log_probs[idx]
                )

                batch_advantages = (
                    advantages[idx]
                )

                batch_returns = (
                    returns[idx]
                )

                logits, values = (
                    self.network(
                        batch_states
                    )
                )

                distribution = (
                    torch.distributions.Categorical(
                        logits=logits
                    )
                )

                new_log_probs = (
                    distribution.log_prob(
                        batch_actions
                    )
                )

                entropy = (
                    distribution.entropy()
                    .mean()
                )

                ratios = torch.exp(
                    new_log_probs -
                    batch_old_log_probs
                )

                unclipped = (
                    ratios *
                    batch_advantages
                )

                clipped = (
                    torch.clamp(
                        ratios,
                        1.0 -
                        self.clip_ratio,
                        1.0 +
                        self.clip_ratio
                    )
                    * batch_advantages
                )

                policy_loss = -torch.min(
                    unclipped,
                    clipped
                ).mean()

                value_loss = (
                    (values.squeeze(-1)
                     - batch_returns) ** 2
                ).mean()

                total_loss = (
                    policy_loss
                    + self.value_coefficient
                    * value_loss
                    - self.entropy_coefficient
                    * entropy
                )

                self.optimizer.zero_grad(
                    set_to_none=True
                )

                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    0.5
                )

                self.optimizer.step()

                metrics[
                    "policy_loss"
                ] += float(
                    policy_loss.item()
                )

                metrics[
                    "value_loss"
                ] += float(
                    value_loss.item()
                )

                metrics[
                    "entropy"
                ] += float(
                    entropy.item()
                )

                update_count += 1

        if update_count > 0:

            for key in metrics:

                metrics[key] /= (
                    update_count
                )

        self.memory.clear()

        return metrics

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    def save(
        self,
        path
    ):

        torch.save(
            {
                "state_size": self.state_size,
                "action_size": self.action_size,
                "model_state": (
                    self.network.state_dict()
                ),
                "optimizer_state": (
                    self.optimizer.state_dict()
                )
            },
            path
        )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    def load(
        self,
        path
    ):

        if not os.path.exists(
            path
        ):
            return False

        try:

            checkpoint = torch.load(
                path,
                map_location=DEVICE
            )

            self.network.load_state_dict(
                checkpoint[
                    "model_state"
                ]
            )

            if (
                "optimizer_state"
                in checkpoint
            ):

                self.optimizer.load_state_dict(
                    checkpoint[
                        "optimizer_state"
                    ]
                )

            return True

        except Exception as exc:

            logger.exception(
                f"Failed to load PPO model: {exc}"
            )

            return False


# ============================================================
# RL TRAINING LOOP
# ============================================================

def train_rl_agent(
    agent,
    environment,
    episodes=100,
    callback=None
):

    history = []

    for episode in range(
        1,
        episodes + 1
    ):

        state = environment.reset()

        episode_reward = 0.0

        while not environment.done:

            (
                action,
                log_probability,
                value,
                probabilities
            ) = agent.select_action(
                state
            )

            (
                next_state,
                reward,
                done,
                info
            ) = environment.step(
                action
            )

            agent.remember(
                state,
                action,
                log_probability,
                reward,
                done,
                value
            )

            state = next_state

            episode_reward += (
                reward
            )

            # Keep rollout memory bounded.
            if len(agent.memory) >= 2048:

                agent.update()

        if len(agent.memory) > 0:

            agent.update()

        result = {
            "episode": episode,
            "reward": float(
                episode_reward
            ),
            "equity": float(
                info["equity"]
            ),
            "trades": int(
                info["total_trades"]
            ),
            "win_rate": float(
                info["win_rate"]
            ),
            "max_drawdown": float(
                info["max_drawdown"]
            )
        }

        history.append(
            result
        )

        if callback:

            callback(
                f"RL Episode {episode}/{episodes} | "
                f"Reward: {episode_reward:.2f} | "
                f"Equity: {info['equity']:.2f} | "
                f"Trades: {info['total_trades']} | "
                f"DD: {info['max_drawdown'] * 100:.2f}%"
            )

    return history


# ============================================================
# RL + ENSEMBLE DECISION FUSION
# ============================================================

class RLDecisionLayer:
    """
    Combines supervised ML predictions with the RL policy.

    The RL agent acts as a decision filter rather than blindly
    replacing the ensemble.

    Example:

        Ensemble → BUY
        RL       → BUY

        => strong agreement

    But:

        Ensemble → BUY
        RL       → SELL

        => conflict → HOLD / veto
    """

    def __init__(
        self,
        agent,
        state_builder=None,
        minimum_rl_confidence=0.45
    ):

        self.agent = agent

        self.state_builder = (
            state_builder
            or TradingStateBuilder()
        )

        self.minimum_rl_confidence = (
            float(
                minimum_rl_confidence
            )
        )

    def decide(
        self,
        market_row,
        ensemble_prediction,
        position=0,
        unrealized_pnl=0.0,
        spread_normalized=0.0
    ):

        state = (
            self.state_builder.build(
                market_row,
                ensemble_prediction,
                position,
                unrealized_pnl,
                spread_normalized
            )
        )

        (
            rl_action,
            _,
            _,
            rl_probabilities
        ) = self.agent.select_action(
            state,
            deterministic=True
        )

        labels = [
            "HOLD",
            "BUY",
            "SELL"
        ]

        rl_signal = labels[
            rl_action
        ]

        rl_confidence = float(
            rl_probabilities[
                rl_action
            ]
        )

        ensemble_signal = (
            ensemble_prediction.get(
                "signal",
                "HOLD"
            )
        )

        # ----------------------------------------------------
        # Fusion rules
        # ----------------------------------------------------

        if ensemble_signal == "HOLD":

            final_signal = "HOLD"

            reason = (
                "ENSEMBLE_HOLD"
            )

        elif rl_confidence < (
            self.minimum_rl_confidence
        ):

            final_signal = "HOLD"

            reason = (
                "RL_LOW_CONFIDENCE"
            )

        elif rl_signal == ensemble_signal:

            final_signal = (
                ensemble_signal
            )

            reason = (
                "ENSEMBLE_RL_AGREEMENT"
            )

        else:

            final_signal = "HOLD"

            reason = (
                "ENSEMBLE_RL_CONFLICT"
            )

        return {
            "signal": final_signal,
            "ensemble_signal": ensemble_signal,
            "rl_signal": rl_signal,
            "rl_confidence": rl_confidence,
            "rl_probabilities": {
                "HOLD": float(
                    rl_probabilities[0]
                ),
                "BUY": float(
                    rl_probabilities[1]
                ),
                "SELL": float(
                    rl_probabilities[2]
                )
            },
            "reason": reason,
            "state_size": len(state)
        }


# ============================================================
# END OF PART 5
# ============================================================
# ============================================================
# PART 6 — ADAPTIVE MARKET REGIME + OPPORTUNITY ENGINE
# ============================================================

class MarketRegime:

    UNKNOWN = "UNKNOWN"
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"
    BREAKOUT = "BREAKOUT"


class AdaptiveRegimeDetector:
    """
    Detects the current market regime using multiple independent
    measurements rather than relying on a single indicator.

    The regime is used to:
        - modify model confidence
        - filter bad trades
        - rank opportunities
        - control aggressiveness
        - inform the RL decision layer
    """

    def __init__(
        self,
        lookback=100
    ):

        self.lookback = int(
            lookback
        )

    # --------------------------------------------------------
    # SAFE NUMERIC HELPER
    # --------------------------------------------------------

    @staticmethod
    def _safe(value, default=0.0):

        try:

            value = float(value)

            if np.isfinite(value):
                return value

        except (
            TypeError,
            ValueError
        ):
            pass

        return default

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    def _atr(
        self,
        df,
        period=14
    ):

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        previous_close = (
            close.shift(1)
        )

        tr = pd.concat(
            [
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs()
            ],
            axis=1
        ).max(axis=1)

        return tr.rolling(
            period
        ).mean()

    # --------------------------------------------------------
    # ADX
    # --------------------------------------------------------

    def _adx(
        self,
        df,
        period=14
    ):

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        up_move = (
            high.diff()
        )

        down_move = (
            -low.diff()
        )

        plus_dm = np.where(
            (up_move > down_move)
            & (up_move > 0),
            up_move,
            0.0
        )

        minus_dm = np.where(
            (down_move > up_move)
            & (down_move > 0),
            down_move,
            0.0
        )

        tr = pd.concat(
            [
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ],
            axis=1
        ).max(axis=1)

        atr = (
            tr.rolling(period)
            .mean()
        )

        plus_di = (
            100 *
            pd.Series(
                plus_dm,
                index=df.index
            ).rolling(period).mean()
            / (atr + 1e-12)
        )

        minus_di = (
            100 *
            pd.Series(
                minus_dm,
                index=df.index
            ).rolling(period).mean()
            / (atr + 1e-12)
        )

        dx = (
            100 *
            (plus_di - minus_di).abs()
            / (
                plus_di +
                minus_di +
                1e-12
            )
        )

        return dx.rolling(
            period
        ).mean()

    # --------------------------------------------------------
    # REGIME ANALYSIS
    # --------------------------------------------------------

    def analyze(
        self,
        df
    ):

        result = {
            "regime": MarketRegime.UNKNOWN,
            "trend_score": 0.0,
            "volatility_score": 0.0,
            "breakout_score": 0.0,
            "adx": 0.0,
            "atr": 0.0,
            "atr_percent": 0.0,
            "confidence_multiplier": 1.0
        }

        if (
            df is None
            or len(df) < max(
                self.lookback,
                50
            )
        ):

            return result

        data = df.copy()

        close = (
            data["close"]
            .astype(float)
        )

        atr = self._atr(
            data,
            14
        )

        adx = self._adx(
            data,
            14
        )

        current_price = (
            close.iloc[-1]
        )

        current_atr = (
            self._safe(
                atr.iloc[-1]
            )
        )

        current_adx = (
            self._safe(
                adx.iloc[-1]
            )
        )

        result["atr"] = (
            current_atr
        )

        result["adx"] = (
            current_adx
        )

        # ----------------------------------------------------
        # ATR AS % OF PRICE
        # ----------------------------------------------------

        atr_percent = (
            current_atr /
            max(
                abs(current_price),
                1e-12
            )
        ) * 100.0

        result["atr_percent"] = (
            atr_percent
        )

        # ----------------------------------------------------
        # TREND MEASUREMENT
        # ----------------------------------------------------

        fast_period = 20
        slow_period = 50

        ema_fast = (
            close.ewm(
                span=fast_period,
                adjust=False
            ).mean()
        )

        ema_slow = (
            close.ewm(
                span=slow_period,
                adjust=False
            ).mean()
        )

        fast = (
            ema_fast.iloc[-1]
        )

        slow = (
            ema_slow.iloc[-1]
        )

        trend_distance = (
            (fast - slow)
            / (
                current_atr +
                1e-12
            )
        )

        trend_score = float(
            np.tanh(
                trend_distance / 3.0
            )
        )

        result["trend_score"] = (
            trend_score
        )

        # ----------------------------------------------------
        # VOLATILITY RELATIVE TO HISTORY
        # ----------------------------------------------------

        valid_atr = (
            atr.dropna()
        )

        if len(valid_atr) >= 30:

            atr_mean = (
                valid_atr.tail(100)
                .mean()
            )

            atr_std = (
                valid_atr.tail(100)
                .std()
            )

            if atr_std > 0:

                volatility_score = (
                    (
                        current_atr -
                        atr_mean
                    ) /
                    atr_std
                )

            else:

                volatility_score = 0.0

        else:

            volatility_score = 0.0

        result[
            "volatility_score"
        ] = float(
            volatility_score
        )

        # ----------------------------------------------------
        # BREAKOUT DETECTION
        # ----------------------------------------------------

        lookback = min(
            20,
            len(close) - 1
        )

        previous_high = (
            close.iloc[
                -lookback - 1:
                -1
            ].max()
        )

        previous_low = (
            close.iloc[
                -lookback - 1:
                -1
            ].min()
        )

        breakout_score = 0.0

        if current_price > previous_high:

            breakout_score = 1.0

        elif current_price < previous_low:

            breakout_score = -1.0

        result[
            "breakout_score"
        ] = breakout_score

        # ----------------------------------------------------
        # REGIME CLASSIFICATION
        # ----------------------------------------------------

        if volatility_score >= 2.0:

            regime = (
                MarketRegime.HIGH_VOLATILITY
            )

        elif volatility_score <= -1.0:

            regime = (
                MarketRegime.LOW_VOLATILITY
            )

        elif (
            breakout_score != 0
            and current_adx >= 20
        ):

            regime = (
                MarketRegime.BREAKOUT
            )

        elif (
            current_adx >= 25
            and trend_score > 0.25
        ):

            regime = (
                MarketRegime.TRENDING_UP
            )

        elif (
            current_adx >= 25
            and trend_score < -0.25
        ):

            regime = (
                MarketRegime.TRENDING_DOWN
            )

        elif current_adx < 20:

            regime = (
                MarketRegime.RANGING
            )

        else:

            regime = (
                MarketRegime.UNKNOWN
            )

        result[
            "regime"
        ] = regime

        # ----------------------------------------------------
        # CONFIDENCE ADJUSTMENT
        # ----------------------------------------------------

        multiplier = 1.0

        if regime == (
            MarketRegime.HIGH_VOLATILITY
        ):

            multiplier *= 0.70

        elif regime == (
            MarketRegime.LOW_VOLATILITY
        ):

            multiplier *= 0.85

        elif regime == (
            MarketRegime.RANGING
        ):

            multiplier *= 0.90

        elif regime == (
            MarketRegime.BREAKOUT
        ):

            multiplier *= 1.05

        elif regime in (
            MarketRegime.TRENDING_UP,
            MarketRegime.TRENDING_DOWN
        ):

            multiplier *= 1.10

        result[
            "confidence_multiplier"
        ] = multiplier

        return result


# ============================================================
# MULTI-TIMEFRAME ANALYZER
# ============================================================

class MultiTimeframeAnalyzer:

    """
    Checks several timeframes and produces a directional
    consensus.

    Default structure:

        M15 → entry context
        H1  → primary trend
        H4  → higher-timeframe confirmation
    """

    def __init__(
        self,
        regime_detector=None
    ):

        self.regime_detector = (
            regime_detector
            or AdaptiveRegimeDetector()
        )

    def analyze(
        self,
        timeframe_data
    ):

        results = {}

        directional_scores = []

        weights = {
            "M5": 0.10,
            "M15": 0.20,
            "H1": 0.35,
            "H4": 0.35,
            "D1": 0.40
        }

        for timeframe, df in (
            timeframe_data.items()
        ):

            if (
                df is None
                or df.empty
            ):

                continue

            regime = (
                self.regime_detector
                .analyze(df)
            )

            score = (
                regime["trend_score"]
            )

            results[
                timeframe
            ] = regime

            directional_scores.append(
                score *
                weights.get(
                    timeframe,
                    0.20
                )
            )

        if directional_scores:

            consensus = float(
                np.clip(
                    sum(
                        directional_scores
                    ),
                    -1.0,
                    1.0
                )
            )

        else:

            consensus = 0.0

        if consensus > 0.25:

            direction = "BUY"

        elif consensus < -0.25:

            direction = "SELL"

        else:

            direction = "HOLD"

        return {
            "direction": direction,
            "consensus": consensus,
            "timeframes": results
        }


# ============================================================
# OPPORTUNITY SCORING
# ============================================================

class OpportunityScorer:

    """
    Converts model + regime + market quality information
    into a normalized opportunity score.

    This is NOT a promise that a high score is profitable.
    It simply ranks currently available opportunities.
    """

    def __init__(
        self,
        minimum_confidence=0.60
    ):

        self.minimum_confidence = (
            float(
                minimum_confidence
            )
        )

    @staticmethod
    def _clip(
        value,
        low=0.0,
        high=1.0
    ):

        return float(
            np.clip(
                value,
                low,
                high
            )
        )

    def score(
        self,
        symbol,
        ensemble_prediction,
        regime_info,
        mtf_info=None,
        spread_points=0.0,
        atr_points=1.0
    ):

        probabilities = (
            ensemble_prediction.get(
                "ensemble_probabilities",
                {}
            )
        )

        buy_probability = float(
            probabilities.get(
                "BUY",
                0.0
            )
        )

        sell_probability = float(
            probabilities.get(
                "SELL",
                0.0
            )
        )

        hold_probability = float(
            probabilities.get(
                "HOLD",
                0.0
            )
        )

        confidence = float(
            ensemble_prediction.get(
                "confidence",
                0.0
            )
        )

        signal = (
            ensemble_prediction.get(
                "signal",
                "HOLD"
            )
        )

        # ----------------------------------------------------
        # DIRECTIONAL EDGE
        # ----------------------------------------------------

        directional_edge = max(
            buy_probability,
            sell_probability
        ) - hold_probability

        directional_score = (
            self._clip(
                (
                    directional_edge +
                    1.0
                ) / 2.0
            )
        )

        # ----------------------------------------------------
        # MODEL CONFIDENCE
        # ----------------------------------------------------

        confidence_score = (
            self._clip(
                confidence
            )
        )

        # ----------------------------------------------------
        # MODEL AGREEMENT
        # ----------------------------------------------------

        agreement = float(
            ensemble_prediction.get(
                "agreement",
                0.0
            )
        )

        agreement_score = (
            self._clip(
                agreement
            )
        )

        # ----------------------------------------------------
        # REGIME QUALITY
        # ----------------------------------------------------

        regime = (
            regime_info.get(
                "regime",
                MarketRegime.UNKNOWN
            )
        )

        regime_multiplier = float(
            regime_info.get(
                "confidence_multiplier",
                1.0
            )
        )

        regime_score = (
            self._clip(
                regime_multiplier /
                1.10
            )
        )

        # ----------------------------------------------------
        # SPREAD QUALITY
        # ----------------------------------------------------

        spread_ratio = (
            spread_points /
            max(
                atr_points,
                1e-9
            )
        )

        if spread_ratio <= 0.02:

            spread_score = 1.0

        elif spread_ratio <= 0.05:

            spread_score = 0.85

        elif spread_ratio <= 0.10:

            spread_score = 0.65

        elif spread_ratio <= 0.20:

            spread_score = 0.35

        else:

            spread_score = 0.0

        # ----------------------------------------------------
        # MULTI-TIMEFRAME CONFIRMATION
        # ----------------------------------------------------

        mtf_score = 0.5

        if mtf_info:

            mtf_direction = (
                mtf_info.get(
                    "direction",
                    "HOLD"
                )
            )

            if (
                mtf_direction == signal
                and signal != "HOLD"
            ):

                mtf_score = 1.0

            elif (
                mtf_direction == "HOLD"
            ):

                mtf_score = 0.5

            else:

                mtf_score = 0.10

        # ----------------------------------------------------
        # FINAL SCORE
        # ----------------------------------------------------

        raw_score = (
            directional_score * 0.25
            + confidence_score * 0.25
            + agreement_score * 0.20
            + regime_score * 0.10
            + spread_score * 0.10
            + mtf_score * 0.10
        )

        score = (
            self._clip(
                raw_score
            )
        )

        # Never call HOLD an attractive trading opportunity.
        if signal == "HOLD":

            score *= 0.25

        return {
            "symbol": symbol,
            "signal": signal,
            "score": float(score),
            "confidence": confidence,
            "agreement": agreement,
            "regime": regime,
            "spread_ratio": float(
                spread_ratio
            ),
            "mtf_direction": (
                mtf_info.get(
                    "direction",
                    "HOLD"
                )
                if mtf_info
                else "UNKNOWN"
            )
        }


# ============================================================
# OPPORTUNITY RANKER
# ============================================================

class OpportunityRanker:

    def __init__(
        self,
        minimum_score=0.60,
        max_opportunities=3
    ):

        self.minimum_score = float(
            minimum_score
        )

        self.max_opportunities = int(
            max_opportunities
        )

    def rank(
        self,
        opportunities
    ):

        valid = []

        for opportunity in (
            opportunities
        ):

            if not opportunity:
                continue

            score = float(
                opportunity.get(
                    "score",
                    0.0
                )
            )

            signal = (
                opportunity.get(
                    "signal",
                    "HOLD"
                )
            )

            if (
                signal != "HOLD"
                and score >=
                self.minimum_score
            ):

                valid.append(
                    opportunity
                )

        valid.sort(
            key=lambda x: x.get(
                "score",
                0.0
            ),
            reverse=True
        )

        return valid[
            :self.max_opportunities
        ]


# ============================================================
# ADAPTIVE SYMBOL UNIVERSE
# ============================================================

class SymbolUniverse:

    """
    Maintains the symbols the bot is allowed to consider.

    The bot can discover broker-specific names such as:

        XAUUSD
        XAUUSDm
        EURUSD
        EURUSD.a

    instead of assuming that every broker uses identical
    symbol names.
    """

    FX_CURRENCIES = {
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "AUD",
        "NZD",
        "CAD",
        "CHF"
    }

    def __init__(
        self,
        mt5_engine
    ):

        self.mt5 = mt5_engine

    def discover(
        self
    ):

        if not self.mt5.connected:

            return []

        discovered = []

        try:

            symbols = (
                mt5.symbols_get()
            )

        except Exception as exc:

            logger.exception(
                f"Symbol discovery failed: {exc}"
            )

            return []

        if symbols is None:

            return []

        for info in symbols:

            name = str(
                info.name
            )

            upper = name.upper()

            is_gold = (
                "XAU" in upper
                or "GOLD" in upper
            )

            # ------------------------------------------------
            # FX DETECTION
            # ------------------------------------------------

            currency_hits = 0

            for currency in (
                self.FX_CURRENCIES
            ):

                if currency in upper:

                    currency_hits += 1

            is_fx = (
                currency_hits >= 2
            )

            if not (
                is_gold
                or is_fx
            ):

                continue

            # ------------------------------------------------
            # BASIC TRADEABILITY FILTER
            # ------------------------------------------------

            if (
                not getattr(
                    info,
                    "visible",
                    True
                )
            ):

                continue

            if (
                getattr(
                    info,
                    "trade_mode",
                    0
                )
                == mt5.SYMBOL_TRADE_MODE_DISABLED
            ):

                continue

            spread = float(
                getattr(
                    info,
                    "spread",
                    0
                )
            )

            point = float(
                getattr(
                    info,
                    "point",
                    0.0
                )
            )

            discovered.append(
                {
                    "symbol": name,
                    "asset_class": (
                        "GOLD"
                        if is_gold
                        else "FOREX"
                    ),
                    "spread": spread,
                    "point": point,
                    "description": str(
                        getattr(
                            info,
                            "description",
                            ""
                        )
                    )
                }
            )

        # Prefer symbols with lower spread.
        discovered.sort(
            key=lambda x: (
                x["spread"]
                if x["spread"] >= 0
                else float("inf")
            )
        )

        return discovered


# ============================================================
# GLOBAL OPPORTUNITY ENGINE
# ============================================================

class GlobalOpportunityEngine:

    """
    Scans multiple FX symbols + Gold and determines which
    opportunities deserve attention.

    IMPORTANT:

    This engine only ranks opportunities.

    It does NOT send orders.

    Execution belongs to the risk/execution layer.
    """

    def __init__(
        self,
        mt5_engine,
        data_engine,
        model_manager=None
    ):

        self.mt5 = mt5_engine

        self.data = data_engine

        self.model_manager = (
            model_manager
        )

        self.regime_detector = (
            AdaptiveRegimeDetector()
        )

        self.mtf_analyzer = (
            MultiTimeframeAnalyzer(
                self.regime_detector
            )
        )

        self.scorer = (
            OpportunityScorer()
        )

        self.ranker = (
            OpportunityRanker(
                minimum_score=0.60,
                max_opportunities=3
            )
        )

        self.universe = (
            SymbolUniverse(
                mt5_engine
            )
        )

    # --------------------------------------------------------
    # SINGLE SYMBOL ANALYSIS
    # --------------------------------------------------------

    def analyze_symbol(
        self,
        symbol,
        model,
        primary_timeframe="H1"
    ):

        try:

            specs = (
                self.mt5
                .get_symbol_specs(
                    symbol
                )
            )

            # -----------------------------------------------
            # PRIMARY DATA
            # -----------------------------------------------

            primary_df = (
                self.data
                .get_cached_data(
                    symbol,
                    primary_timeframe
                )
            )

            if (
                primary_df is None
                or primary_df.empty
            ):

                return None

            featured = (
                FeatureEngine.engineer(
                    primary_df,
                    specs
                )
            )

            if (
                featured.empty
                or len(featured)
                < config.get(
                    "seq_length",
                    64
                )
            ):

                return None

            # -----------------------------------------------
            # ML PREDICTION
            # -----------------------------------------------

            prediction = (
                model.predict(
                    featured
                )
            )

            # -----------------------------------------------
            # REGIME
            # -----------------------------------------------

            regime = (
                self.regime_detector
                .analyze(
                    featured
                )
            )

            # -----------------------------------------------
            # MULTI-TIMEFRAME DATA
            # -----------------------------------------------

            timeframe_data = {
                "M15": self.data.get_cached_data(
                    symbol,
                    "M15"
                ),
                "H1": self.data.get_cached_data(
                    symbol,
                    "H1"
                ),
                "H4": self.data.get_cached_data(
                    symbol,
                    "H4"
                )
            }

            mtf = (
                self.mtf_analyzer
                .analyze(
                    timeframe_data
                )
            )

            # -----------------------------------------------
            # SPREAD
            # -----------------------------------------------

            spread_points = float(
                specs.get(
                    "spread",
                    0
                )
            )

            atr_points = (
                regime.get(
                    "atr",
                    0.0
                ) /
                max(
                    specs.get(
                        "point",
                        1.0
                    ),
                    1e-12
                )
            )

            opportunity = (
                self.scorer.score(
                    symbol=symbol,
                    ensemble_prediction=prediction,
                    regime_info=regime,
                    mtf_info=mtf,
                    spread_points=spread_points,
                    atr_points=atr_points
                )
            )

            opportunity[
                "regime_details"
            ] = regime

            opportunity[
                "mtf_details"
            ] = mtf

            opportunity[
                "prediction"
            ] = prediction

            return opportunity

        except Exception as exc:

            logger.exception(
                f"Opportunity analysis failed for "
                f"{symbol}: {exc}"
            )

            return None

    # --------------------------------------------------------
    # GLOBAL SCAN
    # --------------------------------------------------------

    def scan(
        self,
        models,
        max_symbols=20
    ):

        symbols = (
            self.universe
            .discover()
        )

        opportunities = []

        # ----------------------------------------------------
        # Limit scanner workload.
        # ----------------------------------------------------

        symbols = symbols[
            :max_symbols
        ]

        for symbol_info in symbols:

            symbol = (
                symbol_info[
                    "symbol"
                ]
            )

            model = models.get(
                symbol
            )

            if model is None:

                continue

            if not getattr(
                model,
                "is_trained",
                False
            ):

                continue

            result = (
                self.analyze_symbol(
                    symbol,
                    model
                )
            )

            if result:

                opportunities.append(
                    result
                )

        ranked = (
            self.ranker.rank(
                opportunities
            )
        )

        return {
            "timestamp": (
                datetime.datetime
                .now()
                .isoformat()
            ),
            "scanned_symbols": len(
                symbols
            ),
            "valid_opportunities": len(
                opportunities
            ),
            "ranked_opportunities": ranked
        }


# ============================================================
# END OF PART 6
# ============================================================
# ============================================================
# PART 7 — PROFESSIONAL RISK & POSITION MANAGEMENT ENGINE
# ============================================================

class RiskDecision:
    """
    Immutable-style container for a risk decision.

    The execution layer should NEVER place an order unless
    RiskDecision.approved is True.
    """

    def __init__(
        self,
        approved=False,
        reason="",
        symbol="",
        direction="HOLD",
        volume=0.0,
        entry_price=0.0,
        stop_loss=0.0,
        take_profit=0.0,
        risk_cash=0.0,
        risk_percent=0.0,
        reward_risk=0.0
    ):

        self.approved = bool(
            approved
        )

        self.reason = str(
            reason
        )

        self.symbol = str(
            symbol
        )

        self.direction = str(
            direction
        )

        self.volume = float(
            volume
        )

        self.entry_price = float(
            entry_price
        )

        self.stop_loss = float(
            stop_loss
        )

        self.take_profit = float(
            take_profit
        )

        self.risk_cash = float(
            risk_cash
        )

        self.risk_percent = float(
            risk_percent
        )

        self.reward_risk = float(
            reward_risk
        )

    def to_dict(self):

        return {
            "approved": self.approved,
            "reason": self.reason,
            "symbol": self.symbol,
            "direction": self.direction,
            "volume": self.volume,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "risk_cash": self.risk_cash,
            "risk_percent": self.risk_percent,
            "reward_risk": self.reward_risk
        }


# ============================================================
# RISK ENGINE
# ============================================================

class ProfessionalRiskEngine:

    """
    Central risk authority.

    Responsibilities:

        1. Account-level protection
        2. Daily-loss protection
        3. Drawdown protection
        4. Position-count protection
        5. Symbol exposure protection
        6. Spread protection
        7. Stop-loss validation
        8. Position sizing
        9. Reward/risk validation
        10. Margin protection
        11. Duplicate-position protection

    No ML model is allowed to bypass this class.
    """

    def __init__(
        self,
        mt5_engine
    ):

        self.mt5 = mt5_engine

        self.starting_balance = None

        self.day_start_balance = None

        self.current_day = (
            datetime.date.today()
        )

        self.kill_switch = False

        self.kill_reason = ""

        # ----------------------------------------------------
        # Risk parameters
        # ----------------------------------------------------

        self.risk_per_trade = float(
            config.get(
                "risk_per_trade_percent",
                1.0
            )
        )

        self.max_drawdown = float(
            config.get(
                "max_drawdown_percent",
                10.0
            )
        )

        self.max_daily_loss = float(
            config.get(
                "max_daily_loss_percent",
                3.0
            )
        )

        self.max_open_positions = int(
            config.get(
                "max_open_positions",
                5
            )
        )

        self.max_symbol_positions = int(
            config.get(
                "max_symbol_positions",
                1
            )
        )

        self.max_spread_atr_ratio = float(
            config.get(
                "max_spread_atr_ratio",
                0.20
            )
        )

        self.minimum_reward_risk = float(
            config.get(
                "minimum_reward_risk",
                1.5
            )
        )

        self.max_margin_usage_percent = float(
            config.get(
                "max_margin_usage_percent",
                50.0
            )
        )

        self.max_consecutive_losses = int(
            config.get(
                "max_consecutive_losses",
                5
            )
        )

        self.consecutive_losses = 0

        self.last_equity = None

    # ========================================================
    # ACCOUNT STATE
    # ========================================================

    def initialize_account_state(
        self
    ):

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return False

        balance = float(
            account.get(
                "balance",
                0.0
            )
        )

        if balance <= 0:

            return False

        if self.starting_balance is None:

            self.starting_balance = (
                balance
            )

        if self.day_start_balance is None:

            self.day_start_balance = (
                balance
            )

        self.last_equity = float(
            account.get(
                "equity",
                balance
            )
        )

        return True

    # ========================================================
    # DAY RESET
    # ========================================================

    def update_day_state(
        self
    ):

        today = (
            datetime.date.today()
        )

        if today != self.current_day:

            account = (
                self.mt5.get_account_data()
            )

            if account:

                self.day_start_balance = float(
                    account.get(
                        "equity",
                        account.get(
                            "balance",
                            0.0
                        )
                    )
                )

            self.current_day = today

            self.consecutive_losses = 0

            logger.info(
                "Risk engine: new trading day initialized."
            )

    # ========================================================
    # CURRENT DRAW DOWN
    # ========================================================

    def get_drawdown_percent(
        self
    ):

        if (
            self.starting_balance is None
            or self.starting_balance <= 0
        ):

            return 0.0

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return 0.0

        equity = float(
            account.get(
                "equity",
                0.0
            )
        )

        drawdown = (
            (
                self.starting_balance -
                equity
            )
            /
            self.starting_balance
        ) * 100.0

        return max(
            0.0,
            drawdown
        )

    # ========================================================
    # DAILY LOSS
    # ========================================================

    def get_daily_loss_percent(
        self
    ):

        if (
            self.day_start_balance is None
            or self.day_start_balance <= 0
        ):

            return 0.0

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return 0.0

        equity = float(
            account.get(
                "equity",
                0.0
            )
        )

        loss = (
            (
                self.day_start_balance -
                equity
            )
            /
            self.day_start_balance
        ) * 100.0

        return max(
            0.0,
            loss
        )

    # ========================================================
    # KILL SWITCH
    # ========================================================

    def activate_kill_switch(
        self,
        reason
    ):

        self.kill_switch = True

        self.kill_reason = str(
            reason
        )

        logger.critical(
            f"RISK KILL SWITCH ACTIVATED: "
            f"{self.kill_reason}"
        )

    def reset_kill_switch(
        self
    ):

        self.kill_switch = False

        self.kill_reason = ""

        logger.warning(
            "Risk kill switch manually reset."
        )

    # ========================================================
    # GLOBAL RISK CHECK
    # ========================================================

    def global_risk_check(
        self
    ):

        self.update_day_state()

        if self.kill_switch:

            return False, (
                "Kill switch active: "
                + self.kill_reason
            )

        if not self.mt5.connected:

            return False, (
                "MT5 is not connected."
            )

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return False, (
                "Unable to read MT5 account."
            )

        if not account.get(
            "trade_allowed",
            False
        ):

            return False, (
                "Trading is not allowed "
                "by MT5 account."
            )

        # ----------------------------------------------------
        # MAX ACCOUNT DRAWDOWN
        # ----------------------------------------------------

        drawdown = (
            self.get_drawdown_percent()
        )

        if drawdown >= self.max_drawdown:

            self.activate_kill_switch(
                f"Maximum account drawdown "
                f"reached: {drawdown:.2f}%"
            )

            return False, (
                "Maximum account drawdown exceeded."
            )

        # ----------------------------------------------------
        # DAILY LOSS
        # ----------------------------------------------------

        daily_loss = (
            self.get_daily_loss_percent()
        )

        if daily_loss >= self.max_daily_loss:

            self.activate_kill_switch(
                f"Maximum daily loss "
                f"reached: {daily_loss:.2f}%"
            )

            return False, (
                "Maximum daily loss exceeded."
            )

        # ----------------------------------------------------
        # MARGIN LEVEL
        # ----------------------------------------------------

        margin_level = float(
            account.get(
                "margin_level",
                0.0
            )
            or 0.0
        )

        if (
            margin_level > 0
            and margin_level < 200
        ):

            return False, (
                "Margin level too low."
            )

        return True, "Risk checks passed."

    # ========================================================
    # OPEN POSITION COUNT
    # ========================================================

    def get_open_positions(
        self,
        symbol=None
    ):

        try:

            if symbol:

                positions = (
                    mt5.positions_get(
                        symbol=symbol
                    )
                )

            else:

                positions = (
                    mt5.positions_get()
                )

        except Exception:

            return []

        if positions is None:

            return []

        return list(
            positions
        )

    def check_position_limits(
        self,
        symbol
    ):

        all_positions = (
            self.get_open_positions()
        )

        symbol_positions = (
            self.get_open_positions(
                symbol
            )
        )

        if len(all_positions) >= (
            self.max_open_positions
        ):

            return False, (
                "Maximum open-position "
                "limit reached."
            )

        if len(symbol_positions) >= (
            self.max_symbol_positions
        ):

            return False, (
                f"Maximum position limit "
                f"for {symbol} reached."
            )

        return True, "Position limits passed."

    # ========================================================
    # DUPLICATE / OPPOSITE POSITION CHECK
    # ========================================================

    def check_existing_direction(
        self,
        symbol,
        direction
    ):

        positions = (
            self.get_open_positions(
                symbol
            )
        )

        if not positions:

            return True, "No existing position."

        wanted_type = (
            mt5.POSITION_TYPE_BUY
            if direction == "BUY"
            else mt5.POSITION_TYPE_SELL
        )

        for position in positions:

            if (
                position.type ==
                wanted_type
            ):

                return False, (
                    f"Existing {direction} "
                    f"position already open."
                )

        return True, (
            "No duplicate direction."
        )

    # ========================================================
    # SYMBOL SPECIFICATION
    # ========================================================

    def get_specs(
        self,
        symbol
    ):

        specs = (
            self.mt5
            .get_symbol_specs(
                symbol
            )
        )

        if not specs:

            return None

        required = [
            "point",
            "tick_size",
            "tick_value",
            "vol_min",
            "vol_max",
            "vol_step",
            "stops_level"
        ]

        for key in required:

            if key not in specs:

                return None

        return specs

    # ========================================================
    # STOP DISTANCE CALCULATION
    # ========================================================

    def calculate_stop_distance(
        self,
        atr,
        specs,
        multiplier=1.5
    ):

        point = float(
            specs.get(
                "point",
                0.0
            )
        )

        if point <= 0:

            return 0.0

        atr = float(
            atr
        )

        if atr <= 0:

            return 0.0

        # ATR is a price distance.
        raw_distance = (
            atr *
            float(multiplier)
        )

        minimum_distance = (
            float(
                specs.get(
                    "stops_level",
                    0
                )
            )
            *
            point
        )

        # Broker's minimum stop distance wins.
        distance = max(
            raw_distance,
            minimum_distance +
            point * 2
        )

        return distance

    # ========================================================
    # TAKE PROFIT CALCULATION
    # ========================================================

    def calculate_take_profit(
        self,
        entry,
        stop_distance,
        direction,
        reward_risk=None
    ):

        if reward_risk is None:

            reward_risk = (
                self.minimum_reward_risk
            )

        reward = (
            stop_distance *
            float(reward_risk)
        )

        if direction == "BUY":

            return (
                entry + reward
            )

        elif direction == "SELL":

            return (
                entry - reward
            )

        return entry

    # ========================================================
    # PRICE NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_price(
        price,
        digits
    ):

        return round(
            float(price),
            int(digits)
        )

    # ========================================================
    # VOLUME NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_volume(
        volume,
        specs
    ):

        minimum = float(
            specs.get(
                "vol_min",
                0.01
            )
        )

        maximum = float(
            specs.get(
                "vol_max",
                100.0
            )
        )

        step = float(
            specs.get(
                "vol_step",
                0.01
            )
        )

        if step <= 0:

            step = minimum

        volume = max(
            minimum,
            min(
                maximum,
                float(volume)
            )
        )

        # Floor instead of ordinary round.
        # This prevents accidentally increasing risk.
        steps = math.floor(
            volume / step
        )

        volume = (
            steps * step
        )

        volume = max(
            minimum,
            min(
                maximum,
                volume
            )
        )

        # Determine sensible decimal precision.
        step_string = (
            f"{step:.10f}"
            .rstrip("0")
        )

        if "." in step_string:

            decimals = len(
                step_string.split(
                    "."
                )[1]
            )

        else:

            decimals = 0

        return round(
            volume,
            decimals
        )

    # ========================================================
    # POSITION SIZE FROM CASH RISK
    # ========================================================

    def calculate_position_size(
        self,
        symbol,
        entry_price,
        stop_price,
        risk_percent=None
    ):

        account = (
            self.mt5.get_account_data()
        )

        specs = (
            self.get_specs(
                symbol
            )
        )

        if (
            not account
            or not specs
        ):

            return 0.0

        if risk_percent is None:

            risk_percent = (
                self.risk_per_trade
            )

        balance = float(
            account.get(
                "balance",
                0.0
            )
        )

        risk_cash = (
            balance *
            (
                float(risk_percent)
                / 100.0
            )
        )

        price_distance = abs(
            float(entry_price) -
            float(stop_price)
        )

        tick_size = float(
            specs.get(
                "tick_size",
                0.0
            )
        )

        tick_value = float(
            specs.get(
                "tick_value",
                0.0
            )
        )

        if (
            price_distance <= 0
            or tick_size <= 0
            or tick_value <= 0
            or risk_cash <= 0
        ):

            return 0.0

        # Number of ticks between entry and stop.
        ticks = (
            price_distance /
            tick_size
        )

        # Approximate loss per 1 lot.
        loss_per_lot = (
            ticks *
            tick_value
        )

        if loss_per_lot <= 0:

            return 0.0

        raw_volume = (
            risk_cash /
            loss_per_lot
        )

        return self.normalize_volume(
            raw_volume,
            specs
        )

    # ========================================================
    # ESTIMATED CASH RISK
    # ========================================================

    def estimate_cash_risk(
        self,
        symbol,
        volume,
        entry_price,
        stop_price
    ):

        specs = (
            self.get_specs(
                symbol
            )
        )

        if not specs:

            return 0.0

        tick_size = float(
            specs.get(
                "tick_size",
                0.0
            )
        )

        tick_value = float(
            specs.get(
                "tick_value",
                0.0
            )
        )

        if (
            tick_size <= 0
            or tick_value <= 0
        ):

            return 0.0

        distance = abs(
            float(entry_price) -
            float(stop_price)
        )

        ticks = (
            distance /
            tick_size
        )

        return (
            ticks *
            tick_value *
            float(volume)
        )

    # ========================================================
    # SPREAD FILTER
    # ========================================================

    def check_spread(
        self,
        symbol,
        atr=None
    ):

        specs = (
            self.get_specs(
                symbol
            )
        )

        if not specs:

            return False, (
                "Unable to read symbol specs."
            )

        point = float(
            specs.get(
                "point",
                0.0
            )
        )

        spread_points = float(
            specs.get(
                "spread",
                0.0
            )
        )

        if point <= 0:

            return False, (
                "Invalid symbol point size."
            )

        if atr is None or atr <= 0:

            # Without ATR, use an absolute sanity
            # check rather than silently accepting
            # extreme spreads.
            if spread_points > 100:

                return False, (
                    f"Spread too large: "
                    f"{spread_points:.1f} points."
                )

            return True, "Spread acceptable."

        atr_points = (
            float(atr) /
            point
        )

        if atr_points <= 0:

            return False, (
                "Invalid ATR."
            )

        ratio = (
            spread_points /
            atr_points
        )

        if ratio > (
            self.max_spread_atr_ratio
        ):

            return False, (
                f"Spread/ATR ratio too high: "
                f"{ratio:.3f}"
            )

        return True, (
            f"Spread acceptable: "
            f"{ratio:.3f} ATR."
        )

    # ========================================================
    # MARGIN SAFETY
    # ========================================================

    def check_margin_safety(
        self,
        symbol,
        volume,
        direction
    ):

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return False, (
                "Unable to read account."
            )

        free_margin = float(
            account.get(
                "margin_free",
                0.0
            )
        )

        if free_margin <= 0:

            return False, (
                "No free margin."
            )

        # ----------------------------------------------------
        # We intentionally do NOT blindly trust a manually
        # calculated margin formula because brokers can have
        # different contract specifications.
        #
        # Instead ask MT5 to calculate it.
        # ----------------------------------------------------

        tick = (
            mt5.symbol_info_tick(
                symbol
            )
        )

        if tick is None:

            return False, (
                "Unable to obtain market tick."
            )

        if direction == "BUY":

            order_type = (
                mt5.ORDER_TYPE_BUY
            )

            price = float(
                tick.ask
            )

        else:

            order_type = (
                mt5.ORDER_TYPE_SELL
            )

            price = float(
                tick.bid
            )

        try:

            required_margin = (
                mt5.order_calc_margin(
                    order_type,
                    symbol,
                    float(volume),
                    price
                )
            )

        except Exception as exc:

            logger.warning(
                f"Margin calculation failed: {exc}"
            )

            return False, (
                "MT5 margin calculation failed."
            )

        if required_margin is None:

            return False, (
                "MT5 returned no margin estimate."
            )

        required_margin = float(
            required_margin
        )

        if required_margin <= 0:

            return True, (
                "Margin requirement acceptable."
            )

        margin_usage = (
            required_margin /
            free_margin
        ) * 100.0

        if margin_usage > (
            self.max_margin_usage_percent
        ):

            return False, (
                f"Trade would consume "
                f"{margin_usage:.1f}% of "
                f"available free margin."
            )

        return True, (
            f"Margin usage acceptable: "
            f"{margin_usage:.1f}%."
        )

    # ========================================================
    # COMPLETE TRADE VALIDATION
    # ========================================================

    def validate_trade(
        self,
        symbol,
        direction,
        entry_price,
        stop_price,
        take_profit,
        atr=None,
        requested_risk_percent=None
    ):

        # ----------------------------------------------------
        # GLOBAL RISK
        # ----------------------------------------------------

        ok, reason = (
            self.global_risk_check()
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # DIRECTION
        # ----------------------------------------------------

        if direction not in (
            "BUY",
            "SELL"
        ):

            return RiskDecision(
                approved=False,
                reason="Invalid trade direction.",
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # SYMBOL SPECS
        # ----------------------------------------------------

        specs = (
            self.get_specs(
                symbol
            )
        )

        if not specs:

            return RiskDecision(
                approved=False,
                reason="Missing symbol specifications.",
                symbol=symbol,
                direction=direction
            )

        point = float(
            specs.get(
                "point",
                0.0
            )
        )

        digits = int(
            specs.get(
                "digits",
                5
            )
        )

        if point <= 0:

            return RiskDecision(
                approved=False,
                reason="Invalid symbol point.",
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # POSITION LIMITS
        # ----------------------------------------------------

        ok, reason = (
            self.check_position_limits(
                symbol
            )
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # DUPLICATE DIRECTION
        # ----------------------------------------------------

        ok, reason = (
            self.check_existing_direction(
                symbol,
                direction
            )
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # PRICE VALIDATION
        # ----------------------------------------------------

        entry_price = float(
            entry_price
        )

        stop_price = float(
            stop_price
        )

        take_profit = float(
            take_profit
        )

        if not all(
            np.isfinite(x)
            for x in (
                entry_price,
                stop_price,
                take_profit
            )
        ):

            return RiskDecision(
                approved=False,
                reason="Invalid trade prices.",
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # STOP DIRECTION
        # ----------------------------------------------------

        if direction == "BUY":

            if not (
                stop_price < entry_price
            ):

                return RiskDecision(
                    approved=False,
                    reason=(
                        "BUY stop-loss must be "
                        "below entry."
                    ),
                    symbol=symbol,
                    direction=direction
                )

            if not (
                take_profit > entry_price
            ):

                return RiskDecision(
                    approved=False,
                    reason=(
                        "BUY take-profit must be "
                        "above entry."
                    ),
                    symbol=symbol,
                    direction=direction
                )

        else:

            if not (
                stop_price > entry_price
            ):

                return RiskDecision(
                    approved=False,
                    reason=(
                        "SELL stop-loss must be "
                        "above entry."
                    ),
                    symbol=symbol,
                    direction=direction
                )

            if not (
                take_profit < entry_price
            ):

                return RiskDecision(
                    approved=False,
                    reason=(
                        "SELL take-profit must be "
                        "below entry."
                    ),
                    symbol=symbol,
                    direction=direction
                )

        # ----------------------------------------------------
        # STOP DISTANCE
        # ----------------------------------------------------

        stop_distance = abs(
            entry_price -
            stop_price
        )

        minimum_stop_distance = (
            float(
                specs.get(
                    "stops_level",
                    0
                )
            )
            *
            point
        )

        if (
            stop_distance <
            minimum_stop_distance
        ):

            return RiskDecision(
                approved=False,
                reason=(
                    "Stop-loss is closer than "
                    "broker minimum."
                ),
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # REWARD / RISK
        # ----------------------------------------------------

        reward_distance = abs(
            take_profit -
            entry_price
        )

        if stop_distance <= 0:

            return RiskDecision(
                approved=False,
                reason="Zero stop distance.",
                symbol=symbol,
                direction=direction
            )

        reward_risk = (
            reward_distance /
            stop_distance
        )

        if reward_risk < (
            self.minimum_reward_risk
        ):

            return RiskDecision(
                approved=False,
                reason=(
                    f"Reward/risk "
                    f"{reward_risk:.2f} is below "
                    f"minimum "
                    f"{self.minimum_reward_risk:.2f}."
                ),
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop_price,
                take_profit=take_profit,
                reward_risk=reward_risk
            )

        # ----------------------------------------------------
        # SPREAD
        # ----------------------------------------------------

        ok, reason = (
            self.check_spread(
                symbol,
                atr
            )
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop_price,
                take_profit=take_profit,
                reward_risk=reward_risk
            )

        # ----------------------------------------------------
        # POSITION SIZE
        # ----------------------------------------------------

        volume = (
            self.calculate_position_size(
                symbol=symbol,
                entry_price=entry_price,
                stop_price=stop_price,
                risk_percent=(
                    requested_risk_percent
                    if requested_risk_percent
                    is not None
                    else self.risk_per_trade
                )
            )
        )

        if volume <= 0:

            return RiskDecision(
                approved=False,
                reason=(
                    "Unable to calculate "
                    "valid position size."
                ),
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop_price,
                take_profit=take_profit,
                reward_risk=reward_risk
            )

        # ----------------------------------------------------
        # MARGIN
        # ----------------------------------------------------

        ok, reason = (
            self.check_margin_safety(
                symbol,
                volume,
                direction
            )
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction,
                volume=volume,
                entry_price=entry_price,
                stop_loss=stop_price,
                take_profit=take_profit,
                reward_risk=reward_risk
            )

        # ----------------------------------------------------
        # ESTIMATED CASH RISK
        # ----------------------------------------------------

        cash_risk = (
            self.estimate_cash_risk(
                symbol,
                volume,
                entry_price,
                stop_price
            )
        )

        account = (
            self.mt5.get_account_data()
        )

        balance = float(
            account.get(
                "balance",
                0.0
            )
        ) if account else 0.0

        actual_risk_percent = (
            (
                cash_risk /
                balance
            ) * 100.0
            if balance > 0
            else 0.0
        )

        # ----------------------------------------------------
        # FINAL APPROVAL
        # ----------------------------------------------------

        return RiskDecision(
            approved=True,
            reason="All risk checks passed.",
            symbol=symbol,
            direction=direction,
            volume=volume,
            entry_price=(
                self.normalize_price(
                    entry_price,
                    digits
                )
            ),
            stop_loss=(
                self.normalize_price(
                    stop_price,
                    digits
                )
            ),
            take_profit=(
                self.normalize_price(
                    take_profit,
                    digits
                )
            ),
            risk_cash=cash_risk,
            risk_percent=actual_risk_percent,
            reward_risk=reward_risk
        )

    # ========================================================
    # TRADE RESULT TRACKING
    # ========================================================

    def register_trade_result(
        self,
        profit
    ):

        try:

            profit = float(
                profit
            )

        except (
            TypeError,
            ValueError
        ):

            return

        if profit < 0:

            self.consecutive_losses += 1

            logger.warning(
                f"Consecutive losses: "
                f"{self.consecutive_losses}"
            )

        elif profit > 0:

            self.consecutive_losses = 0

        if (
            self.consecutive_losses
            >= self.max_consecutive_losses
        ):

            self.activate_kill_switch(
                f"Maximum consecutive losses "
                f"reached: "
                f"{self.consecutive_losses}"
            )

    # ========================================================
    # RISK STATUS
    # ========================================================

    def status(
        self
    ):

        account = (
            self.mt5.get_account_data()
        )

        if not account:

            return {
                "available": False,
                "kill_switch": self.kill_switch
            }

        return {
            "available": True,
            "kill_switch": self.kill_switch,
            "kill_reason": self.kill_reason,
            "balance": float(
                account.get(
                    "balance",
                    0.0
                )
            ),
            "equity": float(
                account.get(
                    "equity",
                    0.0
                )
            ),
            "drawdown_percent": (
                self.get_drawdown_percent()
            ),
            "daily_loss_percent": (
                self.get_daily_loss_percent()
            ),
            "open_positions": len(
                self.get_open_positions()
            ),
            "consecutive_losses": (
                self.consecutive_losses
            ),
            "max_drawdown_percent": (
                self.max_drawdown
            ),
            "max_daily_loss_percent": (
                self.max_daily_loss
            ),
            "risk_per_trade_percent": (
                self.risk_per_trade
            )
        }


# ============================================================
# DYNAMIC ATR STOP / TARGET ENGINE
# ============================================================

class DynamicStopTargetEngine:

    """
    Creates volatility-aware SL/TP levels.

    The model can decide direction, while this component
    determines sensible distances based on current ATR.
    """

    def __init__(
        self,
        risk_engine,
        stop_atr_multiplier=1.5,
        reward_risk=2.0
    ):

        self.risk = risk_engine

        self.stop_atr_multiplier = float(
            stop_atr_multiplier
        )

        self.reward_risk = float(
            reward_risk
        )

    def generate(
        self,
        symbol,
        direction,
        entry_price,
        atr
    ):

        specs = (
            self.risk.get_specs(
                symbol
            )
        )

        if not specs:

            return None

        distance = (
            self.risk
            .calculate_stop_distance(
                atr=atr,
                specs=specs,
                multiplier=(
                    self.stop_atr_multiplier
                )
            )
        )

        if distance <= 0:

            return None

        if direction == "BUY":

            stop = (
                entry_price -
                distance
            )

            target = (
                entry_price +
                distance *
                self.reward_risk
            )

        elif direction == "SELL":

            stop = (
                entry_price +
                distance
            )

            target = (
                entry_price -
                distance *
                self.reward_risk
            )

        else:

            return None

        digits = int(
            specs.get(
                "digits",
                5
            )
        )

        return {
            "entry": self.risk.normalize_price(
                entry_price,
                digits
            ),
            "stop_loss": self.risk.normalize_price(
                stop,
                digits
            ),
            "take_profit": self.risk.normalize_price(
                target,
                digits
            ),
            "distance": distance,
            "reward_risk": self.reward_risk
        }


# ============================================================
# PORTFOLIO EXPOSURE MANAGER
# ============================================================

class PortfolioExposureManager:

    """
    Prevents the bot from unknowingly stacking highly
    correlated trades.

    Example:

        EURUSD BUY
        GBPUSD BUY
        AUDUSD BUY

    could all effectively represent a large USD-short
    exposure.

    This layer doesn't require a perfect correlation model;
    it applies conservative currency/exposure grouping.
    """

    def __init__(
        self,
        mt5_engine
    ):

        self.mt5 = mt5_engine

        self.currency_groups = {}

    # --------------------------------------------------------
    # PARSE FOREX CURRENCY PAIR
    # --------------------------------------------------------

    @staticmethod
    def parse_pair(
        symbol
    ):

        upper = (
            str(symbol)
            .upper()
        )

        currencies = [
            "USD",
            "EUR",
            "GBP",
            "JPY",
            "AUD",
            "NZD",
            "CAD",
            "CHF"
        ]

        found = []

        for currency in currencies:

            if currency in upper:

                found.append(
                    currency
                )

        if len(found) >= 2:

            return (
                found[0],
                found[1]
            )

        return None

    # --------------------------------------------------------
    # EXPOSURE CHECK
    # --------------------------------------------------------

    def check(
        self,
        symbol,
        direction,
        max_same_currency_exposure=3
    ):

        positions = (
            mt5.positions_get()
        )

        if positions is None:

            positions = []

        pair = (
            self.parse_pair(
                symbol
            )
        )

        # Gold is treated as a separate asset group.
        if pair is None:

            return True, (
                "No FX currency exposure "
                "detected."
            )

        base, quote = pair

        exposure_count = 0

        for position in positions:

            existing_pair = (
                self.parse_pair(
                    position.symbol
                )
            )

            if existing_pair is None:

                continue

            existing_base, existing_quote = (
                existing_pair
            )

            same_base = (
                existing_base == base
            )

            same_quote = (
                existing_quote == quote
            )

            # Conservative exposure approximation.
            if (
                same_base
                or same_quote
                or existing_base == quote
                or existing_quote == base
            ):

                exposure_count += 1

        if exposure_count >= (
            max_same_currency_exposure
        ):

            return False, (
                "Currency exposure limit "
                "reached."
            )

        return True, (
            "Portfolio exposure acceptable."
        )


# ============================================================
# RISK ORCHESTRATOR
# ============================================================

class RiskOrchestrator:

    """
    Single interface used later by the execution engine.

    Flow:

        ML
         ↓
        Regime
         ↓
        Opportunity
         ↓
        Stop/Target
         ↓
        RiskOrchestrator
         ↓
        APPROVED / REJECTED
         ↓
        Execution
    """

    def __init__(
        self,
        mt5_engine
    ):

        self.mt5 = mt5_engine

        self.risk = (
            ProfessionalRiskEngine(
                mt5_engine
            )
        )

        self.stop_target = (
            DynamicStopTargetEngine(
                self.risk
            )
        )

        self.exposure = (
            PortfolioExposureManager(
                mt5_engine
            )
        )

        self.risk.initialize_account_state()

    # --------------------------------------------------------
    # CREATE TRADE DECISION
    # --------------------------------------------------------

    def evaluate(
        self,
        symbol,
        direction,
        atr,
        entry_price=None,
        confidence=1.0,
        requested_risk=None
    ):

        if direction not in (
            "BUY",
            "SELL"
        ):

            return RiskDecision(
                approved=False,
                reason="No executable signal.",
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # Confidence-based risk scaling
        # ----------------------------------------------------

        if requested_risk is None:

            requested_risk = (
                self.risk.risk_per_trade
            )

        confidence = float(
            np.clip(
                confidence,
                0.0,
                1.0
            )
        )

        # Do not let confidence increase risk above
        # configured maximum.
        adaptive_risk = (
            requested_risk *
            (
                0.50 +
                0.50 * confidence
            )
        )

        adaptive_risk = min(
            adaptive_risk,
            self.risk.risk_per_trade
        )

        # ----------------------------------------------------
        # Current market price
        # ----------------------------------------------------

        if entry_price is None:

            tick = (
                mt5.symbol_info_tick(
                    symbol
                )
            )

            if tick is None:

                return RiskDecision(
                    approved=False,
                    reason="No market tick.",
                    symbol=symbol,
                    direction=direction
                )

            entry_price = (
                float(tick.ask)
                if direction == "BUY"
                else float(tick.bid)
            )

        # ----------------------------------------------------
        # Exposure check
        # ----------------------------------------------------

        ok, reason = (
            self.exposure.check(
                symbol,
                direction
            )
        )

        if not ok:

            return RiskDecision(
                approved=False,
                reason=reason,
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # Dynamic SL / TP
        # ----------------------------------------------------

        levels = (
            self.stop_target.generate(
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                atr=atr
            )
        )

        if levels is None:

            return RiskDecision(
                approved=False,
                reason=(
                    "Unable to calculate "
                    "SL/TP levels."
                ),
                symbol=symbol,
                direction=direction
            )

        # ----------------------------------------------------
        # Final validation
        # ----------------------------------------------------

        return self.risk.validate_trade(
            symbol=symbol,
            direction=direction,
            entry_price=levels["entry"],
            stop_price=levels["stop_loss"],
            take_profit=levels["take_profit"],
            atr=atr,
            requested_risk_percent=adaptive_risk
        )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    def status(
        self
    ):

        return self.risk.status()


# ============================================================
# END OF PART 7
# ============================================================
# ============================================================
# PART 7 — EXECUTION, POSITION MANAGEMENT & SAFETY ENGINE
# ============================================================

class ExecutionEngine:
    """
    Central execution layer.

    IMPORTANT:
    - Simulation/paper mode is the default.
    - Every live order passes through RiskEngine + safety checks.
    - No model is allowed to directly submit an MT5 order.
    """

    def __init__(self, mt5_engine, risk_engine):
        self.mt5 = mt5_engine
        self.risk = risk_engine

        self.enabled = False
        self.paper_mode = True

        self.last_orders = deque(maxlen=500)
        self.last_error = ""
        self.daily_start_equity = None

    # --------------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------------

    def initialize(self):
        if not self.mt5.connected:
            return False

        account = self.mt5.get_account_data()

        if not account:
            return False

        self.daily_start_equity = float(
            account.get("equity", account.get("balance", 0.0))
        )

        self.paper_mode = not bool(
            config.get("live_trading", False)
        )

        self.enabled = True

        logger.info(
            "Execution engine initialized | paper_mode=%s",
            self.paper_mode
        )

        return True

    # --------------------------------------------------------
    # ACCOUNT SAFETY
    # --------------------------------------------------------

    def account_safety_check(self):

        if not self.enabled:
            return False, "Execution engine disabled."

        account = self.mt5.get_account_data()

        if not account:
            return False, "Unable to read MT5 account."

        if not account.get("trade_allowed", False):
            return False, "MT5 reports trading is not allowed."

        equity = float(account.get("equity", 0.0))
        balance = float(account.get("balance", 0.0))

        if equity <= 0 or balance <= 0:
            return False, "Invalid account equity/balance."

        margin_level = account.get("margin_level", 0)

        if margin_level and margin_level < 200:
            return False, "Margin level below safety threshold."

        max_dd = float(config.get("max_drawdown_percent", 10.0))

        if self.daily_start_equity:
            dd = (
                (self.daily_start_equity - equity)
                / self.daily_start_equity
            ) * 100.0

            if dd >= max_dd:
                return False, (
                    f"Drawdown protection triggered: "
                    f"{dd:.2f}% >= {max_dd:.2f}%"
                )

        return True, "OK"

    # --------------------------------------------------------
    # SYMBOL POSITION CHECK
    # --------------------------------------------------------

    def get_positions(self, symbol=None):

        if not self.mt5.connected:
            return []

        try:
            positions = mt5.positions_get(symbol=symbol)

            if positions is None:
                return []

            return list(positions)

        except Exception as exc:
            logger.exception("Position lookup failed: %s", exc)
            return []

    # --------------------------------------------------------
    # CURRENT POSITION DIRECTION
    # --------------------------------------------------------

    def current_direction(self, symbol):

        positions = self.get_positions(symbol)

        buy_volume = 0.0
        sell_volume = 0.0

        for p in positions:

            if p.type == mt5.POSITION_TYPE_BUY:
                buy_volume += float(p.volume)

            elif p.type == mt5.POSITION_TYPE_SELL:
                sell_volume += float(p.volume)

        if buy_volume > sell_volume:
            return 1

        if sell_volume > buy_volume:
            return -1

        return 0

    # --------------------------------------------------------
    # PRICE SNAPSHOT
    # --------------------------------------------------------

    def get_price(self, symbol):

        try:
            tick = mt5.symbol_info_tick(symbol)

            if tick is None:
                return None

            return {
                "bid": float(tick.bid),
                "ask": float(tick.ask),
                "last": float(
                    getattr(
                        tick,
                        "last",
                        (tick.bid + tick.ask) / 2
                    )
                ),
                "spread": float(tick.ask - tick.bid)
            }

        except Exception as exc:
            logger.exception(
                "Price retrieval failed for %s: %s",
                symbol,
                exc
            )
            return None

    # --------------------------------------------------------
    # NORMALIZE VOLUME
    # --------------------------------------------------------

    def normalize_volume(self, symbol, volume):

        specs = self.mt5.get_symbol_specs(symbol)

        if not specs:
            return None

        minimum = float(specs.get("vol_min", 0.01))
        maximum = float(specs.get("vol_max", 100.0))
        step = float(specs.get("vol_step", 0.01))

        if step <= 0:
            step = minimum if minimum > 0 else 0.01

        volume = max(minimum, min(maximum, float(volume)))

        steps = math.floor(volume / step)

        normalized = steps * step

        normalized = max(minimum, normalized)
        normalized = min(maximum, normalized)

        decimals = 0

        step_text = f"{step:.10f}".rstrip("0")

        if "." in step_text:
            decimals = len(step_text.split(".")[1])

        return round(normalized, decimals)

    # --------------------------------------------------------
    # BUILD ORDER
    # --------------------------------------------------------

    def build_order(
        self,
        symbol,
        direction,
        volume,
        sl,
        tp,
        comment="AI Adaptive"
    ):

        if direction not in (1, -1):
            return None, "Invalid direction."

        price = self.get_price(symbol)

        if not price:
            return None, "No market price available."

        volume = self.normalize_volume(symbol, volume)

        if volume is None:
            return None, "Unable to normalize volume."

        if direction == 1:
            order_type = mt5.ORDER_TYPE_BUY
            execution_price = price["ask"]

        else:
            order_type = mt5.ORDER_TYPE_SELL
            execution_price = price["bid"]

        order = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": float(execution_price),
            "sl": float(sl) if sl else 0.0,
            "tp": float(tp) if tp else 0.0,
            "deviation": int(
                config.get("max_deviation_points", 20)
            ),
            "magic": int(
                config.get("magic_number", 999111)
            ),
            "comment": str(comment)[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        return order, "OK"

    # --------------------------------------------------------
    # PAPER ORDER
    # --------------------------------------------------------

    def paper_order(
        self,
        symbol,
        direction,
        volume,
        sl=None,
        tp=None,
        confidence=0.0,
        regime="UNKNOWN"
    ):

        price = self.get_price(symbol)

        if not price:
            return {
                "success": False,
                "mode": "PAPER",
                "error": "No price available."
            }

        execution_price = (
            price["ask"]
            if direction == 1
            else price["bid"]
        )

        order_record = {
            "timestamp": datetime.datetime.now().isoformat(),
            "symbol": symbol,
            "direction": "BUY" if direction == 1 else "SELL",
            "volume": float(volume),
            "price": execution_price,
            "sl": sl,
            "tp": tp,
            "confidence": float(confidence),
            "regime": regime,
            "mode": "PAPER",
            "success": True,
        }

        self.last_orders.append(order_record)

        logger.info(
            "PAPER ORDER | %s | %s | %.4f | price=%s | confidence=%.2f",
            symbol,
            order_record["direction"],
            volume,
            execution_price,
            confidence
        )

        return order_record

    # --------------------------------------------------------
    # LIVE ORDER
    # --------------------------------------------------------

    def live_order(
        self,
        symbol,
        direction,
        volume,
        sl=None,
        tp=None,
        confidence=0.0,
        regime="UNKNOWN"
    ):

        safe, reason = self.account_safety_check()

        if not safe:
            return {
                "success": False,
                "mode": "LIVE",
                "error": reason
            }

        order, reason = self.build_order(
            symbol=symbol,
            direction=direction,
            volume=volume,
            sl=sl,
            tp=tp,
            comment="AI Adaptive"
        )

        if order is None:
            return {
                "success": False,
                "mode": "LIVE",
                "error": reason
            }

        try:

            result = mt5.order_send(order)

            if result is None:

                error = str(mt5.last_error())

                logger.error(
                    "MT5 order_send returned None: %s",
                    error
                )

                return {
                    "success": False,
                    "mode": "LIVE",
                    "error": error
                }

            success = result.retcode in (
                mt5.TRADE_RETCODE_DONE,
                mt5.TRADE_RETCODE_PLACED,
                mt5.TRADE_RETCODE_DONE_PARTIAL,
            )

            record = {
                "timestamp": datetime.datetime.now().isoformat(),
                "symbol": symbol,
                "direction": (
                    "BUY" if direction == 1 else "SELL"
                ),
                "volume": float(volume),
                "price": float(
                    getattr(result, "price", order["price"])
                ),
                "sl": sl,
                "tp": tp,
                "confidence": float(confidence),
                "regime": regime,
                "mode": "LIVE",
                "success": bool(success),
                "retcode": int(result.retcode),
                "comment": str(
                    getattr(result, "comment", "")
                ),
            }

            self.last_orders.append(record)

            if success:
                logger.info(
                    "LIVE ORDER SUCCESS | %s | %s | %.4f",
                    symbol,
                    record["direction"],
                    volume
                )
            else:
                logger.error(
                    "LIVE ORDER REJECTED | %s",
                    record["comment"]
                )

            return record

        except Exception as exc:

            logger.exception(
                "Live execution exception: %s",
                exc
            )

            return {
                "success": False,
                "mode": "LIVE",
                "error": str(exc)
            }

    # --------------------------------------------------------
    # UNIFIED ORDER INTERFACE
    # --------------------------------------------------------

    def execute(
        self,
        symbol,
        direction,
        volume,
        sl=None,
        tp=None,
        confidence=0.0,
        regime="UNKNOWN"
    ):

        if direction not in (1, -1):
            return {
                "success": False,
                "error": "Direction must be 1 or -1."
            }

        if volume <= 0:
            return {
                "success": False,
                "error": "Volume must be positive."
            }

        safe, reason = self.account_safety_check()

        if not safe:
            return {
                "success": False,
                "error": reason
            }

        if self.paper_mode:
            return self.paper_order(
                symbol,
                direction,
                volume,
                sl,
                tp,
                confidence,
                regime
            )

        return self.live_order(
            symbol,
            direction,
            volume,
            sl,
            tp,
            confidence,
            regime
        )

    # --------------------------------------------------------
    # CLOSE POSITION
    # --------------------------------------------------------

    def close_position(self, position):

        if position is None:
            return {
                "success": False,
                "error": "No position supplied."
            }

        symbol = position.symbol
        volume = float(position.volume)

        if self.paper_mode:

            record = {
                "timestamp": datetime.datetime.now().isoformat(),
                "symbol": symbol,
                "ticket": int(position.ticket),
                "volume": volume,
                "mode": "PAPER",
                "action": "CLOSE",
                "success": True,
            }

            self.last_orders.append(record)

            logger.info(
                "PAPER CLOSE | %s | ticket=%s",
                symbol,
                position.ticket
            )

            return record

        price = self.get_price(symbol)

        if not price:
            return {
                "success": False,
                "error": "Unable to obtain closing price."
            }

        if position.type == mt5.POSITION_TYPE_BUY:

            order_type = mt5.ORDER_TYPE_SELL
            price_value = price["bid"]

        else:

            order_type = mt5.ORDER_TYPE_BUY
            price_value = price["ask"]

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "position": int(position.ticket),
            "price": float(price_value),
            "deviation": int(
                config.get("max_deviation_points", 20)
            ),
            "magic": int(
                config.get("magic_number", 999111)
            ),
            "comment": "AI Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        try:

            result = mt5.order_send(request)

            if result is None:
                return {
                    "success": False,
                    "error": str(mt5.last_error())
                }

            success = result.retcode in (
                mt5.TRADE_RETCODE_DONE,
                mt5.TRADE_RETCODE_DONE_PARTIAL,
            )

            record = {
                "timestamp": datetime.datetime.now().isoformat(),
                "symbol": symbol,
                "ticket": int(position.ticket),
                "volume": volume,
                "mode": "LIVE",
                "action": "CLOSE",
                "success": success,
                "retcode": int(result.retcode),
                "comment": str(
                    getattr(result, "comment", "")
                ),
            }

            self.last_orders.append(record)

            return record

        except Exception as exc:

            logger.exception(
                "Position close failed: %s",
                exc
            )

            return {
                "success": False,
                "error": str(exc)
            }


# ============================================================
# SIGNAL DECISION ENGINE
# ============================================================

class SignalDecisionEngine:

    def __init__(self):
        self.min_confidence = float(
            config.get("min_confidence", 70.0)
        )

        self.cooldown_seconds = int(
            config.get("signal_cooldown_seconds", 300)
        )

        self.last_signal_time = {}

    def _cooldown_ok(self, symbol):

        now = time.time()

        previous = self.last_signal_time.get(symbol, 0)

        return (
            now - previous
            >= self.cooldown_seconds
        )

    def evaluate(
        self,
        symbol,
        probabilities,
        regime="UNKNOWN",
        spread_ok=True
    ):

        if probabilities is None:
            return {
                "action": 0,
                "label": "HOLD",
                "confidence": 0.0,
                "approved": False,
                "reason": "No probabilities."
            }

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        if probabilities.size != 3:
            return {
                "action": 0,
                "label": "HOLD",
                "confidence": 0.0,
                "approved": False,
                "reason": "Invalid probability vector."
            }

        if not np.isfinite(probabilities).all():
            return {
                "action": 0,
                "label": "HOLD",
                "confidence": 0.0,
                "approved": False,
                "reason": "Non-finite probabilities."
            }

        total = probabilities.sum()

        if total <= 0:
            return {
                "action": 0,
                "label": "HOLD",
                "confidence": 0.0,
                "approved": False,
                "reason": "Invalid probability total."
            }

        probabilities /= total

        action = int(np.argmax(probabilities))

        confidence = float(
            probabilities[action] * 100.0
        )

        labels = {
            0: "HOLD",
            1: "BUY",
            2: "SELL"
        }

        label = labels[action]

        if label == "HOLD":
            return {
                "action": 0,
                "label": "HOLD",
                "confidence": confidence,
                "approved": False,
                "reason": "Model selected HOLD."
            }

        if confidence < self.min_confidence:

            return {
                "action": action,
                "label": label,
                "confidence": confidence,
                "approved": False,
                "reason": (
                    f"Confidence {confidence:.2f}% "
                    f"below {self.min_confidence:.2f}%."
                )
            }

        if not spread_ok:

            return {
                "action": action,
                "label": label,
                "confidence": confidence,
                "approved": False,
                "reason": "Spread filter rejected signal."
            }

        if not self._cooldown_ok(symbol):

            return {
                "action": action,
                "label": label,
                "confidence": confidence,
                "approved": False,
                "reason": "Signal cooldown active."
            }

        self.last_signal_time[symbol] = time.time()

        return {
            "action": action,
            "label": label,
            "confidence": confidence,
            "approved": True,
            "reason": "Signal passed decision filters.",
            "regime": regime,
            "probabilities": probabilities.tolist(),
        }


# ============================================================
# TRADE JOURNAL
# ============================================================

class TradeJournal:

    def __init__(self):

        self.path = LOGS_DIR / "trade_journal.jsonl"

        self.records = deque(maxlen=5000)

        self.load()

    def load(self):

        if not self.path.exists():
            return

        try:

            with open(
                self.path,
                "r",
                encoding="utf-8"
            ) as f:

                for line in f:

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        self.records.append(
                            json.loads(line)
                        )
                    except json.JSONDecodeError:
                        continue

        except Exception as exc:

            logger.warning(
                "Could not load trade journal: %s",
                exc
            )

    def record(self, data):

        data = dict(data)

        data.setdefault(
            "timestamp",
            datetime.datetime.now().isoformat()
        )

        self.records.append(data)

        try:

            with open(
                self.path,
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    json.dumps(
                        data,
                        default=str
                    ) + "\n"
                )

        except Exception as exc:

            logger.error(
                "Journal write failed: %s",
                exc
            )

    def recent(self, limit=100):

        return list(self.records)[-limit:]

    def statistics(self):

        closed = [
            x for x in self.records
            if x.get("action") == "CLOSE"
        ]

        profits = []

        for trade in closed:

            try:

                profit = float(
                    trade.get("profit", 0)
                )

                profits.append(profit)

            except Exception:
                pass

        if not profits:

            return {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "net_profit": 0.0
            }

        wins = [
            x for x in profits
            if x > 0
        ]

        losses = [
            x for x in profits
            if x < 0
        ]

        return {
            "trades": len(profits),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": (
                len(wins) / len(profits) * 100
            ),
            "net_profit": float(
                np.sum(profits)
            )
        }


# ============================================================
# GLOBAL ENGINE FACTORY
# ============================================================

def create_execution_stack(mt5_engine, risk_engine):

    execution = ExecutionEngine(
        mt5_engine,
        risk_engine
    )

    decision = SignalDecisionEngine()

    journal = TradeJournal()

    execution.initialize()

    return {
        "execution": execution,
        "decision": decision,
        "journal": journal,
    }


logger.info(
    "PART 7 loaded: execution + decision + journal engines."
)
# ============================================================
# PART 8 — MULTI-SYMBOL AI OPPORTUNITY SCANNER
# ============================================================

class OpportunityScanner:
    """
    Scans multiple Forex + Gold instruments and ranks them
    by model confidence, market regime, volatility, spread,
    and signal quality.

    The scanner does NOT blindly trade every signal.
    It produces a ranked opportunity list for the execution
    layer.
    """

    def __init__(self, mt5_engine, data_engine, models):
        self.mt5 = mt5_engine
        self.data = data_engine
        self.models = models

        self.results = []
        self.last_scan = None

        self.timeframe = config.get(
            "scanner_timeframe",
            "H1"
        )

        self.max_symbols = int(
            config.get(
                "scanner_max_symbols",
                20
            )
        )

        self.min_confidence = float(
            config.get(
                "min_confidence",
                70.0
            )
        )

    # --------------------------------------------------------
    # SYMBOL DISCOVERY
    # --------------------------------------------------------

    def get_candidate_symbols(self):

        symbols = self.mt5.discover_symbols()

        if not symbols:
            return []

        candidates = []

        for info in symbols:

            symbol = info.get("name")

            if not symbol:
                continue

            symbol_upper = symbol.upper()

            is_gold = (
                "XAU" in symbol_upper
                or "GOLD" in symbol_upper
            )

            is_forex = (
                info.get("type") == "FOREX"
            )

            if not (is_gold or is_forex):
                continue

            candidates.append(info)

        # Prefer Gold + liquid instruments.
        candidates.sort(
            key=lambda x: (
                0
                if "GOLD" in x["name"].upper()
                or "XAU" in x["name"].upper()
                else 1,
                x.get("spread", 999999)
            )
        )

        return candidates[:self.max_symbols]

    # --------------------------------------------------------
    # MODEL CREATION / LOADING
    # --------------------------------------------------------

    def ensure_model(self, symbol, df_features):

        if symbol in self.models:

            model = self.models[symbol]

            if model.is_trained:
                return model

        if df_features.empty:
            return None

        model = EnsembleEngine(
            len(
                getattr(
                    model if symbol in self.models else None,
                    "feats",
                    [
                        "ret",
                        "atr_14",
                        "rsi_14",
                        "sma_dist"
                    ]
                )
            ),
            symbol
        )

        self.models[symbol] = model

        # Try loading an existing trained model first.
        if model.load():
            logger.info(
                "Loaded existing model for %s",
                symbol
            )

            return model

        return None

    # --------------------------------------------------------
    # SPREAD FILTER
    # --------------------------------------------------------

    def spread_analysis(self, symbol):

        price = None

        try:
            price = mt5.symbol_info_tick(symbol)
        except Exception:
            pass

        if price is None:
            return {
                "ok": False,
                "spread": None,
                "reason": "No tick data."
            }

        bid = float(price.bid)
        ask = float(price.ask)

        if bid <= 0 or ask <= 0 or ask <= bid:
            return {
                "ok": False,
                "spread": None,
                "reason": "Invalid market prices."
            }

        spread = ask - bid

        specs = self.mt5.get_symbol_specs(
            symbol
        )

        point = float(
            specs.get("point", 0.00001)
        )

        spread_points = spread / max(
            point,
            1e-12
        )

        max_spread = config.get(
            "max_spread_points"
        )

        # If the user has not configured a maximum,
        # don't arbitrarily reject a symbol.
        if max_spread is None:

            return {
                "ok": True,
                "spread": spread,
                "spread_points": spread_points,
                "reason": "No spread limit configured."
            }

        ok = (
            spread_points
            <= float(max_spread)
        )

        return {
            "ok": ok,
            "spread": spread,
            "spread_points": spread_points,
            "reason": (
                "Spread acceptable."
                if ok
                else "Spread too high."
            )
        }

    # --------------------------------------------------------
    # MODEL INFERENCE
    # --------------------------------------------------------

    def model_signal(
        self,
        symbol,
        df_features,
        model
    ):

        if model is None:
            return None

        if not model.is_trained:
            return None

        seq_len = int(
            config.get(
                "seq_length",
                30
            )
        )

        if len(df_features) < seq_len:
            return None

        try:

            feature_values = (
                df_features[
                    model.feats
                ].values
            )

            scaled = model.scaler.transform(
                feature_values
            )

            sequence = scaled[-seq_len:]

            probabilities, component_probs = (
                model.predict_proba(sequence)
            )

            probabilities = np.asarray(
                probabilities,
                dtype=np.float64
            )

            if not np.isfinite(
                probabilities
            ).all():

                return None

            probabilities = (
                probabilities
                / max(
                    probabilities.sum(),
                    1e-12
                )
            )

            action = int(
                np.argmax(probabilities)
            )

            labels = [
                "HOLD",
                "BUY",
                "SELL"
            ]

            confidence = float(
                probabilities[action] * 100
            )

            return {
                "action": action,
                "label": labels[action],
                "confidence": confidence,
                "probabilities": (
                    probabilities.tolist()
                ),
                "components": component_probs,
            }

        except Exception as exc:

            logger.exception(
                "Inference failed for %s: %s",
                symbol,
                exc
            )

            return None

    # --------------------------------------------------------
    # MARKET QUALITY SCORE
    # --------------------------------------------------------

    def market_quality_score(
        self,
        df,
        spread_data,
        regime
    ):

        if df.empty:
            return 0.0

        score = 50.0

        # ---------------------------------------------
        # Spread quality
        # ---------------------------------------------

        if spread_data.get("ok"):

            spread_points = spread_data.get(
                "spread_points"
            )

            if spread_points is not None:

                if spread_points <= 2:
                    score += 20

                elif spread_points <= 5:
                    score += 10

                elif spread_points <= 10:
                    score -= 5

                else:
                    score -= 15

        else:
            score -= 25

        # ---------------------------------------------
        # Data quality
        # ---------------------------------------------

        if len(df) >= 5000:
            score += 10

        elif len(df) >= 1000:
            score += 5

        else:
            score -= 10

        # ---------------------------------------------
        # Regime quality
        # ---------------------------------------------

        if regime == "TRENDING":
            score += 10

        elif regime == "HIGH_VOLATILITY":
            score += 3

        elif regime == "RANGING":
            score += 2

        elif regime == "UNCERTAIN":
            score -= 10

        return float(
            np.clip(score, 0, 100)
        )

    # --------------------------------------------------------
    # OPPORTUNITY SCORE
    # --------------------------------------------------------

    def opportunity_score(
        self,
        confidence,
        quality,
        regime,
        signal
    ):

        score = 0.0

        # Model confidence is the largest component.
        score += confidence * 0.60

        # Market quality.
        score += quality * 0.25

        # Regime adjustment.
        regime_bonus = {
            "TRENDING": 10.0,
            "HIGH_VOLATILITY": 4.0,
            "RANGING": 0.0,
            "UNCERTAIN": -15.0
        }

        score += regime_bonus.get(
            regime,
            -5.0
        )

        # HOLD isn't an opportunity.
        if signal == "HOLD":
            score *= 0.25

        return float(
            np.clip(score, 0, 100)
        )

    # --------------------------------------------------------
    # SCAN ONE SYMBOL
    # --------------------------------------------------------

    def scan_symbol(self, symbol):

        result = {
            "symbol": symbol,
            "signal": "HOLD",
            "confidence": 0.0,
            "regime": "UNKNOWN",
            "quality": 0.0,
            "score": 0.0,
            "spread_ok": False,
            "data_bars": 0,
            "model_loaded": False,
            "approved": False,
            "reason": "",
        }

        try:

            # ---------------------------------------------
            # Market data
            # ---------------------------------------------

            df = self.data.get_cached_data(
                symbol,
                self.timeframe
            )

            if df is None or df.empty:

                result["reason"] = (
                    "No market data."
                )

                return result

            result["data_bars"] = len(df)

            # ---------------------------------------------
            # Feature engineering
            # ---------------------------------------------

            specs = (
                self.mt5.get_symbol_specs(
                    symbol
                )
            )

            df_features = (
                FeatureEngine.engineer(
                    df,
                    specs
                )
            )

            if df_features.empty:

                result["reason"] = (
                    "Feature engineering failed."
                )

                return result

            # ---------------------------------------------
            # Regime
            # ---------------------------------------------

            regime = RegimeDetector.detect(
                df_features
            )

            result["regime"] = regime

            # ---------------------------------------------
            # Spread
            # ---------------------------------------------

            spread = self.spread_analysis(
                symbol
            )

            result["spread_ok"] = bool(
                spread.get("ok")
            )

            # ---------------------------------------------
            # Quality
            # ---------------------------------------------

            quality = self.market_quality_score(
                df_features,
                spread,
                regime
            )

            result["quality"] = quality

            # ---------------------------------------------
            # Model
            # ---------------------------------------------

            model = self.ensure_model(
                symbol,
                df_features
            )

            if model is None:

                result["reason"] = (
                    "No trained model available."
                )

                return result

            result["model_loaded"] = True

            # ---------------------------------------------
            # Signal
            # ---------------------------------------------

            signal = self.model_signal(
                symbol,
                df_features,
                model
            )

            if signal is None:

                result["reason"] = (
                    "Model inference unavailable."
                )

                return result

            result["signal"] = signal["label"]
            result["confidence"] = (
                signal["confidence"]
            )

            # ---------------------------------------------
            # Opportunity score
            # ---------------------------------------------

            score = self.opportunity_score(
                confidence=signal["confidence"],
                quality=quality,
                regime=regime,
                signal=signal["label"]
            )

            result["score"] = score

            # ---------------------------------------------
            # Final approval
            # ---------------------------------------------

            if signal["label"] == "HOLD":

                result["reason"] = (
                    "Model recommends HOLD."
                )

                return result

            if (
                signal["confidence"]
                < self.min_confidence
            ):

                result["reason"] = (
                    "Confidence below threshold."
                )

                return result

            if not spread.get("ok"):

                result["reason"] = (
                    spread.get(
                        "reason",
                        "Spread rejected."
                    )
                )

                return result

            if regime == "UNCERTAIN":

                result["reason"] = (
                    "Market regime uncertain."
                )

                return result

            result["approved"] = True

            result["reason"] = (
                "Opportunity passed scanner filters."
            )

            result["probabilities"] = (
                signal["probabilities"]
            )

            result["components"] = (
                signal["components"]
            )

            return result

        except Exception as exc:

            logger.exception(
                "Scanner failure for %s: %s",
                symbol,
                exc
            )

            result["reason"] = str(exc)

            return result

    # --------------------------------------------------------
    # GLOBAL SCAN
    # --------------------------------------------------------

    def scan(self):

        start = time.time()

        candidates = (
            self.get_candidate_symbols()
        )

        results = []

        for info in candidates:

            symbol = info.get("name")

            if not symbol:
                continue

            result = self.scan_symbol(
                symbol
            )

            results.append(result)

        # ---------------------------------------------
        # Rank best opportunities first.
        # ---------------------------------------------

        results.sort(
            key=lambda x: (
                bool(x.get("approved")),
                float(x.get("score", 0.0)),
                float(x.get("confidence", 0.0))
            ),
            reverse=True
        )

        self.results = results

        self.last_scan = datetime.datetime.now()

        elapsed = time.time() - start

        logger.info(
            "Global scan completed | symbols=%d | "
            "approved=%d | %.2fs",
            len(results),
            sum(
                1
                for x in results
                if x.get("approved")
            ),
            elapsed
        )

        return results

    # --------------------------------------------------------
    # BEST OPPORTUNITY
    # --------------------------------------------------------

    def best_opportunity(self):

        approved = [
            x for x in self.results
            if x.get("approved")
        ]

        if not approved:
            return None

        return max(
            approved,
            key=lambda x: (
                x.get("score", 0.0)
            )
        ]

    # --------------------------------------------------------
    # TOP OPPORTUNITIES
    # --------------------------------------------------------

    def top_opportunities(
        self,
        limit=5
    ):

        approved = [
            x for x in self.results
            if x.get("approved")
        ]

        approved.sort(
            key=lambda x: (
                x.get("score", 0.0)
            ),
            reverse=True
        )

        return approved[:limit]


# ============================================================
# PORTFOLIO ALLOCATION ENGINE
# ============================================================

class PortfolioAllocator:
    """
    Determines how much risk can be allocated to a signal.

    This does NOT calculate a fake "perfect" lot size.
    It uses the actual MT5 symbol specifications through
    the existing RiskEngine.
    """

    def __init__(self, mt5_engine, risk_engine):

        self.mt5 = mt5_engine
        self.risk = risk_engine

    def calculate_atr_stop(
        self,
        df,
        multiplier=2.0
    ):

        if df is None or df.empty:
            return None

        if "atr_14" not in df.columns:
            return None

        atr = float(
            df["atr_14"].iloc[-1]
        )

        if not np.isfinite(atr):
            return None

        if atr <= 0:
            return None

        return atr * float(multiplier)

    def calculate_levels(
        self,
        symbol,
        direction,
        df,
        risk_reward=2.0,
        atr_multiplier=2.0
    ):

        if direction not in (1, -1):
            return None

        price = mt5.symbol_info_tick(
            symbol
        )

        if price is None:
            return None

        bid = float(price.bid)
        ask = float(price.ask)

        if direction == 1:
            entry = ask
        else:
            entry = bid

        stop_distance = (
            self.calculate_atr_stop(
                df,
                atr_multiplier
            )
        )

        if stop_distance is None:
            return None

        specs = (
            self.mt5.get_symbol_specs(
                symbol
            )
        )

        if not specs:
            return None

        point = float(
            specs.get("point", 0.00001)
        )

        if point <= 0:
            return None

        minimum_stop = (
            float(
                specs.get(
                    "stops_level",
                    0
                )
            ) * point
        )

        stop_distance = max(
            stop_distance,
            minimum_stop + point * 2
        )

        if direction == 1:

            sl = entry - stop_distance
            tp = entry + (
                stop_distance
                * risk_reward
            )

        else:

            sl = entry + stop_distance
            tp = entry - (
                stop_distance
                * risk_reward
            )

        return {
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "stop_distance": stop_distance,
            "risk_reward": risk_reward,
        }

    def calculate_volume(
        self,
        symbol,
        stop_distance
    ):

        specs = (
            self.mt5.get_symbol_specs(
                symbol
            )
        )

        account = (
            self.mt5.get_account_data()
        )

        if not specs or not account:
            return None

        point = float(
            specs.get("point", 0)
        )

        tick_size = float(
            specs.get("tick_size", 0)
        )

        tick_value = float(
            specs.get("tick_value", 0)
        )

        if (
            point <= 0
            or tick_size <= 0
            or tick_value <= 0
        ):
            return None

        risk_percent = float(
            config.get(
                "risk_per_trade_percent",
                1.0
            )
        )

        balance = float(
            account.get(
                "balance",
                0
            )
        )

        risk_cash = (
            balance
            * risk_percent
            / 100.0
        )

        ticks = (
            stop_distance
            / tick_size
        )

        loss_per_lot = (
            ticks
            * tick_value
        )

        if loss_per_lot <= 0:
            return None

        raw_volume = (
            risk_cash
            / loss_per_lot
        )

        minimum = float(
            specs.get(
                "vol_min",
                0.01
            )
        )

        maximum = float(
            specs.get(
                "vol_max",
                100.0
            )
        )

        step = float(
            specs.get(
                "vol_step",
                0.01
            )
        )

        if step <= 0:
            step = minimum

        raw_volume = max(
            minimum,
            min(
                maximum,
                raw_volume
            )
        )

        volume = (
            math.floor(
                raw_volume / step
            )
            * step
        )

        return max(
            minimum,
            min(
                maximum,
                volume
            )
        )


# ============================================================
# OPPORTUNITY EXECUTION ORCHESTRATOR
# ============================================================

class AITradeOrchestrator:

    def __init__(
        self,
        mt5_engine,
        data_engine,
        risk_engine,
        models
    ):

        self.mt5 = mt5_engine
        self.data = data_engine
        self.risk = risk_engine
        self.models = models

        self.execution = ExecutionEngine(
            mt5_engine,
            risk_engine
        )

        self.decision = SignalDecisionEngine()

        self.journal = TradeJournal()

        self.scanner = OpportunityScanner(
            mt5_engine,
            data_engine,
            models
        )

        self.allocator = PortfolioAllocator(
            mt5_engine,
            risk_engine
        )

        self.running = False

        self.last_scan_results = []

    # --------------------------------------------------------
    # START
    # --------------------------------------------------------

    def start(self):

        if not self.mt5.connected:
            logger.error(
                "Cannot start AI orchestrator: MT5 disconnected."
            )
            return False

        if not self.execution.initialize():
            return False

        self.running = True

        logger.info(
            "AI Trade Orchestrator STARTED."
        )

        return True

    # --------------------------------------------------------
    # STOP
    # --------------------------------------------------------

    def stop(self):

        self.running = False

        logger.info(
            "AI Trade Orchestrator STOPPED."
        )

    # --------------------------------------------------------
    # SCAN
    # --------------------------------------------------------

    def scan_market(self):

        if not self.running:
            return []

        results = self.scanner.scan()

        self.last_scan_results = results

        return results

    # --------------------------------------------------------
    # EXECUTE BEST OPPORTUNITY
    # --------------------------------------------------------

    def execute_best(self):

        if not self.running:
            return {
                "success": False,
                "error": "Orchestrator is stopped."
            }

        results = self.scan_market()

        if not results:

            return {
                "success": False,
                "error": "No scan results."
            }

        best = self.scanner.best_opportunity()

        if best is None:

            return {
                "success": False,
                "error": "No approved opportunity."
            }

        symbol = best["symbol"]

        direction = (
            1
            if best["signal"] == "BUY"
            else -1
        )

        # ----------------------------------------------------
        # Re-fetch data immediately before execution.
        # This avoids using stale scanner data.
        # ----------------------------------------------------

        df = self.data.get_cached_data(
            symbol,
            self.scanner.timeframe
        )

        specs = self.mt5.get_symbol_specs(
            symbol
        )

        df_features = (
            FeatureEngine.engineer(
                df,
                specs
            )
        )

        if df_features.empty:

            return {
                "success": False,
                "error": (
                    "Fresh feature data unavailable."
                )
            }

        # ----------------------------------------------------
        # Position check
        # ----------------------------------------------------

        existing_direction = (
            self.execution.current_direction(
                symbol
            )
        )

        if existing_direction == direction:

            return {
                "success": False,
                "error": (
                    "Existing position already "
                    "has the same direction."
                ),
                "symbol": symbol
            }

        # ----------------------------------------------------
        # Maximum position protection
        # ----------------------------------------------------

        positions = self.execution.get_positions()

        max_positions = int(
            config.get(
                "max_open_positions",
                5
            )
        )

        if len(positions) >= max_positions:

            return {
                "success": False,
                "error": (
                    "Maximum portfolio positions reached."
                )
            }

        # ----------------------------------------------------
        # Calculate SL / TP
        # ----------------------------------------------------

        levels = self.allocator.calculate_levels(
            symbol=symbol,
            direction=direction,
            df=df_features,
            risk_reward=float(
                config.get(
                    "risk_reward",
                    2.0
                )
            ),
            atr_multiplier=float(
                config.get(
                    "atr_stop_multiplier",
                    2.0
                )
            )
        )

        if levels is None:

            return {
                "success": False,
                "error": (
                    "Unable to calculate "
                    "risk levels."
                )
            }

        # ----------------------------------------------------
        # Calculate actual risk-based volume
        # ----------------------------------------------------

        volume = self.allocator.calculate_volume(
            symbol,
            levels["stop_distance"]
        )

        if volume is None:

            return {
                "success": False,
                "error": (
                    "Unable to calculate "
                    "position size."
                )
            }

        # ----------------------------------------------------
        # Final execution
        # ----------------------------------------------------

        result = self.execution.execute(
            symbol=symbol,
            direction=direction,
            volume=volume,
            sl=levels["sl"],
            tp=levels["tp"],
            confidence=best["confidence"],
            regime=best["regime"]
        )

        # ----------------------------------------------------
        # Journal
        # ----------------------------------------------------

        journal_record = {
            "action": "OPEN",
            "symbol": symbol,
            "direction": (
                "BUY"
                if direction == 1
                else "SELL"
            ),
            "volume": volume,
            "entry": levels["entry"],
            "sl": levels["sl"],
            "tp": levels["tp"],
            "confidence": best["confidence"],
            "score": best["score"],
            "regime": best["regime"],
            "execution_mode": (
                "PAPER"
                if self.execution.paper_mode
                else "LIVE"
            ),
            "success": result.get(
                "success",
                False
            ),
            "error": result.get(
                "error",
                ""
            )
        }

        self.journal.record(
            journal_record
        )

        return {
            **result,
            "symbol": symbol,
            "direction": direction,
            "volume": volume,
            "levels": levels,
            "opportunity": best,
        }


logger.info(
    "PART 8 loaded: multi-symbol scanner + "
    "portfolio allocator + AI orchestrator."
)
# ============================================================
# PART 9 — RL + ADAPTIVE AI DECISION LAYER
# ============================================================

class RLPolicyNet(nn.Module):
    """Compact actor-critic network for PPO-style learning."""

    def __init__(self, state_size=12, actions=3):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.actor = nn.Linear(64, actions)
        self.critic = nn.Linear(64, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h)


class AdaptiveRLAgent:
    """
    Lightweight PPO-style reinforcement-learning layer.

    Actions:
        0 = HOLD
        1 = BUY
        2 = SELL

    RL is used as a decision/filter layer rather than replacing
    the supervised LSTM/Transformer ensemble.
    """

    def __init__(self, symbol, state_size=12):
        self.symbol = symbol
        self.state_size = state_size
        self.action_size = 3

        self.gamma = float(
            config.get("rl_gamma", 0.99)
        )
        self.clip = float(
            config.get("rl_clip", 0.20)
        )
        self.lr = float(
            config.get("rl_learning_rate", 0.0003)
        )

        self.net = RLPolicyNet(
            state_size,
            self.action_size
        ).to(DEVICE)

        self.optimizer = optim.Adam(
            self.net.parameters(),
            lr=self.lr
        )

        self.memory = []

        self.trained = False
        self.training_steps = 0

        self.model_path = (
            MODELS_DIR
            / symbol
            / "rl_policy.pt"
        )

        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.load()

    # --------------------------------------------------------
    # STATE
    # --------------------------------------------------------

    def build_state(
        self,
        df,
        ml_probs,
        regime,
        position=0
    ):
        """
        Converts current market + ML information into a
        normalized RL state.
        """

        if df is None or df.empty:
            return None

        row = df.iloc[-1]

        def val(name, default=0.0):
            try:
                x = float(row.get(name, default))
                return x if np.isfinite(x) else default
            except Exception:
                return default

        rsi = val("rsi_14", 50.0) / 100.0

        atr = val("atr_14")
        ret = val("ret")

        sma_dist = val("sma_dist")

        # Compress potentially large values.
        atr_scaled = np.tanh(atr * 10000)
        ret_scaled = np.tanh(ret * 1000)
        sma_scaled = np.tanh(sma_dist)

        regime_map = {
            "TRENDING": 1.0,
            "RANGING": 0.0,
            "HIGH_VOLATILITY": 0.5,
            "UNCERTAIN": -1.0
        }

        regime_value = regime_map.get(
            regime,
            0.0
        )

        probs = np.asarray(
            ml_probs,
            dtype=np.float32
        )

        if len(probs) != 3:
            probs = np.array(
                [1 / 3, 1 / 3, 1 / 3],
                dtype=np.float32
            )

        state = np.array([
            rsi,
            atr_scaled,
            ret_scaled,
            sma_scaled,
            probs[0],
            probs[1],
            probs[2],
            regime_value,
            float(position),
            float(probs.max()),
            float(probs[1] - probs[2]),
            float(abs(probs[1] - probs[2]))
        ], dtype=np.float32)

        return state

    # --------------------------------------------------------
    # ACTION
    # --------------------------------------------------------

    def act(self, state, deterministic=False):

        if state is None:
            return 0, 1 / 3, np.zeros(3)

        x = torch.tensor(
            state,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        self.net.eval()

        with torch.no_grad():
            logits, value = self.net(x)
            probs = torch.softmax(
                logits,
                dim=-1
            )

        if deterministic:
            action = int(
                torch.argmax(probs, dim=-1).item()
            )
        else:
            dist = torch.distributions.Categorical(
                probs
            )
            action = int(
                dist.sample().item()
            )

        confidence = float(
            probs[0, action].item()
        )

        return (
            action,
            confidence,
            probs[0].cpu().numpy()
        )

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        if state is None:
            return

        self.memory.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            (
                None
                if next_state is None
                else np.asarray(
                    next_state,
                    dtype=np.float32
                )
            ),
            bool(done)
        ))

        max_memory = int(
            config.get(
                "rl_memory_size",
                10000
            )
        )

        if len(self.memory) > max_memory:
            self.memory = self.memory[-max_memory:]

    # --------------------------------------------------------
    # REWARD
    # --------------------------------------------------------

    @staticmethod
    def reward_from_trade(
        pnl,
        drawdown=0.0,
        transaction_cost=0.0
    ):
        """
        Risk-adjusted reward.

        Profits are rewarded, losses penalized, while excessive
        drawdown receives an additional penalty.
        """

        pnl = float(pnl)
        drawdown = max(
            0.0,
            float(drawdown)
        )

        reward = np.tanh(
            pnl / max(
                float(
                    config.get(
                        "rl_reward_scale",
                        10.0
                    )
                ),
                1e-6
            )
        )

        reward -= (
            min(drawdown, 1.0)
            * 0.5
        )

        reward -= (
            abs(transaction_cost)
            * 0.1
        )

        return float(reward)

    # --------------------------------------------------------
    # PPO-STYLE UPDATE
    # --------------------------------------------------------

    def learn(self, epochs=3):

        if len(self.memory) < 32:
            return False

        batch = self.memory[-min(
            len(self.memory),
            int(
                config.get(
                    "rl_batch_size",
                    256
                )
            )
        ):]

        states = torch.tensor(
            np.array([x[0] for x in batch]),
            dtype=torch.float32,
            device=DEVICE
        )

        actions = torch.tensor(
            [x[1] for x in batch],
            dtype=torch.long,
            device=DEVICE
        )

        rewards = np.array(
            [x[2] for x in batch],
            dtype=np.float32
        )

        # Discounted returns.
        returns = []
        running = 0.0

        for r in reversed(rewards):
            running = r + self.gamma * running
            returns.append(running)

        returns.reverse()

        returns = torch.tensor(
            returns,
            dtype=torch.float32,
            device=DEVICE
        )

        returns = (
            returns - returns.mean()
        ) / (
            returns.std() + 1e-8
        )

        self.net.train()

        for _ in range(epochs):

            logits, values = self.net(
                states
            )

            dist = torch.distributions.Categorical(
                logits=logits
            )

            log_probs = dist.log_prob(
                actions
            )

            advantages = (
                returns
                - values.squeeze(-1).detach()
            )

            actor_loss = -(
                log_probs * advantages
            ).mean()

            critic_loss = nn.functional.mse_loss(
                values.squeeze(-1),
                returns
            )

            entropy = dist.entropy().mean()

            loss = (
                actor_loss
                + 0.5 * critic_loss
                - 0.01 * entropy
            )

            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.net.parameters(),
                1.0
            )

            self.optimizer.step()

        self.training_steps += 1
        self.trained = True

        self.save()

        # Keep recent experiences rather than endlessly
        # accumulating everything.
        self.memory = self.memory[-1000:]

        return True

    # --------------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------------

    def save(self):

        try:
            torch.save({
                "state_dict": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "training_steps": self.training_steps,
                "trained": self.trained
            }, self.model_path)

        except Exception as exc:
            logger.error(
                "RL save failed %s: %s",
                self.symbol,
                exc
            )

    def load(self):

        if not self.model_path.exists():
            return False

        try:

            checkpoint = torch.load(
                self.model_path,
                map_location=DEVICE
            )

            self.net.load_state_dict(
                checkpoint["state_dict"]
            )

            if "optimizer" in checkpoint:
                self.optimizer.load_state_dict(
                    checkpoint["optimizer"]
                )

            self.training_steps = checkpoint.get(
                "training_steps",
                0
            )

            self.trained = checkpoint.get(
                "trained",
                True
            )

            return True

        except Exception as exc:

            logger.warning(
                "RL model load failed for %s: %s",
                self.symbol,
                exc
            )

            return False


# ============================================================
# RL + SUPERVISED ENSEMBLE FUSION
# ============================================================

class AdaptiveDecisionEngine:

    def __init__(self, models):

        self.models = models
        self.rl_agents = {}

        self.rl_weight = float(
            config.get(
                "rl_weight",
                0.25
            )
        )

        self.ml_weight = (
            1.0 - self.rl_weight
        )

    def get_agent(self, symbol):

        if symbol not in self.rl_agents:

            self.rl_agents[symbol] = (
                AdaptiveRLAgent(symbol)
            )

        return self.rl_agents[symbol]

    def decide(
        self,
        symbol,
        df,
        ml_signal,
        regime,
        position=0
    ):

        if not ml_signal:

            return {
                "action": 0,
                "label": "HOLD",
                "confidence": 0.0,
                "rl_action": 0,
                "rl_confidence": 0.0,
                "approved": False,
                "reason": "No ML signal."
            }

        ml_probs = np.asarray(
            ml_signal.get(
                "probabilities",
                [1 / 3, 1 / 3, 1 / 3]
            ),
            dtype=np.float32
        )

        agent = self.get_agent(symbol)

        state = agent.build_state(
            df,
            ml_probs,
            regime,
            position
        )

        rl_action, rl_confidence, rl_probs = (
            agent.act(
                state,
                deterministic=True
            )
        )

        # Combine supervised ML probabilities with RL policy.
        final_probs = (
            ml_probs * self.ml_weight
            + rl_probs * self.rl_weight
        )

        final_probs = (
            final_probs
            / max(
                final_probs.sum(),
                1e-8
            )
        )

        action = int(
            np.argmax(final_probs)
        )

        labels = [
            "HOLD",
            "BUY",
            "SELL"
        ]

        confidence = float(
            final_probs[action] * 100
        )

        # RL disagreement is treated as a caution signal,
        # not an automatic magical veto.
        disagreement = (
            rl_action != action
        )

        min_conf = float(
            config.get(
                "min_confidence",
                70.0
            )
        )

        approved = (
            action != 0
            and confidence >= min_conf
            and regime != "UNCERTAIN"
        )

        reason = "Decision approved."

        if action == 0:
            reason = "Combined model says HOLD."

        elif confidence < min_conf:
            reason = "Combined confidence below threshold."

        elif regime == "UNCERTAIN":
            reason = "Market regime uncertain."

        elif disagreement:
            reason = (
                "ML/RL disagreement — "
                "reduced conviction."
            )

            # Require stronger confidence when the
            # independent decision layers disagree.
            approved = (
                approved
                and confidence >= min_conf + 5
            )

        return {
            "action": action,
            "label": labels[action],
            "confidence": confidence,
            "ml_action": int(
                np.argmax(ml_probs)
            ),
            "ml_confidence": float(
                ml_probs.max() * 100
            ),
            "rl_action": rl_action,
            "rl_confidence": (
                rl_confidence * 100
            ),
            "rl_probabilities": (
                rl_probs.tolist()
            ),
            "final_probabilities": (
                final_probs.tolist()
            ),
            "disagreement": disagreement,
            "approved": approved,
            "reason": reason,
            "state": state
        }

    # --------------------------------------------------------
    # FEEDBACK
    # --------------------------------------------------------

    def learn_from_result(
        self,
        symbol,
        decision,
        pnl,
        drawdown=0.0,
        transaction_cost=0.0,
        next_state=None,
        done=True
    ):

        if not decision:
            return False

        agent = self.get_agent(symbol)

        state = decision.get("state")

        if state is None:
            return False

        reward = agent.reward_from_trade(
            pnl=pnl,
            drawdown=drawdown,
            transaction_cost=transaction_cost
        )

        agent.remember(
            state=state,
            action=int(
                decision.get(
                    "action",
                    0
                )
            ),
            reward=reward,
            next_state=next_state,
            done=done
        )

        # Training is deliberately batched rather than
        # changing the policy after every single trade.
        min_memory = int(
            config.get(
                "rl_min_training_memory",
                64
            )
        )

        if len(agent.memory) >= min_memory:

            return agent.learn(
                epochs=int(
                    config.get(
                        "rl_epochs",
                        3
                    )
                )
            )

        return False


# ============================================================
# CONNECT ADAPTIVE DECISION ENGINE TO ORCHESTRATOR
# ============================================================

# Create the adaptive decision layer for the existing
# orchestrator if the required objects already exist.

try:

    if "AITradeOrchestrator" in globals():

        _old_orchestrator_init = (
            AITradeOrchestrator.__init__
        )

        def _adaptive_orchestrator_init(
            self,
            mt5_engine,
            data_engine,
            risk_engine,
            models
        ):

            _old_orchestrator_init(
                self,
                mt5_engine,
                data_engine,
                risk_engine,
                models
            )

            self.adaptive_ai = (
                AdaptiveDecisionEngine(
                    models
                )
            )

            self.last_decision = None

        AITradeOrchestrator.__init__ = (
            _adaptive_orchestrator_init
        )

        logger.info(
            "Adaptive RL decision layer attached."
        )

except Exception as exc:

    logger.warning(
        "Could not attach adaptive layer: %s",
        exc
    )


logger.info(
    "PART 9 loaded: RL + adaptive ensemble "
    "decision architecture."
)

# ============================================================
# END PART 9
# ============================================================
# ============================================================
# PART 10 — RUNTIME BOOTSTRAP / APPLICATION LAUNCHER
# ============================================================

import traceback


class ApplicationRuntime:
    """
    Central startup/shutdown manager.

    Responsibilities:
        - Validate required classes
        - Load configuration
        - Connect to MT5
        - Initialize AI components
        - Start the desktop GUI
        - Handle clean shutdown
        - Catch fatal runtime errors
    """

    REQUIRED_COMPONENTS = [
        "MT5Engine",
        "DataEngine",
        "FeatureEngine",
        "EnsembleEngine",
        "RegimeDetector",
        "RiskEngine",
        "Backtester",
        "OpportunityScanner",
        "PortfolioAllocator",
        "AITradeOrchestrator",
        "RLPolicyNet",
        "AdaptiveRLAgent",
        "AdaptiveDecisionEngine",
    ]

    def __init__(self):

        self.mt5 = None
        self.data = None
        self.risk = None
        self.models = {}
        self.orchestrator = None

        self.started = False

    # --------------------------------------------------------
    # VALIDATE PROGRAM STRUCTURE
    # --------------------------------------------------------

    def validate_components(self):

        logger.info(
            "Validating application components..."
        )

        missing = []

        current_globals = globals()

        for component in self.REQUIRED_COMPONENTS:

            if component not in current_globals:

                missing.append(component)

        if missing:

            logger.error(
                "Missing components: %s",
                ", ".join(missing)
            )

            return False

        logger.info(
            "Component validation successful."
        )

        return True

    # --------------------------------------------------------
    # VALIDATE CONFIG
    # --------------------------------------------------------

    def validate_config(self):

        global config

        if not isinstance(config, dict):

            logger.warning(
                "Invalid configuration detected. "
                "Reloading defaults."
            )

            config = DEFAULT_CONFIG.copy()

        # Safe defaults.
        defaults = {
            "live_trading": False,
            "magic_number": 999111,
            "risk_per_trade_percent": 1.0,
            "max_drawdown_percent": 10.0,
            "max_open_positions": 5,
            "target_horizon_bars": 5,
            "seq_length": 30,
            "min_confidence": 70.0,

            "risk_reward": 2.0,
            "atr_stop_multiplier": 2.0,

            "scanner_timeframe": "H1",
            "scanner_max_symbols": 20,

            "rl_weight": 0.25,
            "rl_gamma": 0.99,
            "rl_clip": 0.20,
            "rl_learning_rate": 0.0003,
            "rl_memory_size": 10000,
            "rl_batch_size": 256,
            "rl_epochs": 3,
            "rl_min_training_memory": 64,
            "rl_reward_scale": 10.0,
        }

        changed = False

        for key, value in defaults.items():

            if key not in config:

                config[key] = value
                changed = True

        # Never allow nonsense values.
        config["risk_per_trade_percent"] = max(
            0.01,
            min(
                float(
                    config["risk_per_trade_percent"]
                ),
                5.0
            )
        )

        config["max_open_positions"] = max(
            1,
            int(
                config["max_open_positions"]
            )
        )

        config["seq_length"] = max(
            5,
            int(
                config["seq_length"]
            )
        )

        config["min_confidence"] = max(
            0.0,
            min(
                float(
                    config["min_confidence"]
                ),
                100.0
            )
        )

        if changed:

            try:

                with open(
                    CONFIG_FILE,
                    "w",
                    encoding="utf-8"
                ) as f:

                    json.dump(
                        config,
                        f,
                        indent=4
                    )

            except Exception as exc:

                logger.warning(
                    "Could not save configuration: %s",
                    exc
                )

        logger.info(
            "Configuration validated."
        )

        return True

    # --------------------------------------------------------
    # MT5 INITIALIZATION
    # --------------------------------------------------------

    def initialize_mt5(self):

        logger.info(
            "Connecting to MetaTrader 5..."
        )

        self.mt5 = MT5Engine()

        if not self.mt5.connect():

            logger.error(
                "MT5 connection failed."
            )

            return False

        account = (
            self.mt5.get_account_data()
        )

        if account:

            logger.info(
                "Connected to MT5 | "
                "Login=%s | Server=%s | "
                "Balance=%.2f | Equity=%.2f",
                account.get("login"),
                account.get("server"),
                account.get("balance", 0.0),
                account.get("equity", 0.0)
            )

        return True

    # --------------------------------------------------------
    # INITIALIZE AI
    # --------------------------------------------------------

    def initialize_ai(self):

        if self.mt5 is None:

            logger.error(
                "MT5 must be initialized first."
            )

            return False

        self.data = DataEngine(
            self.mt5
        )

        self.risk = RiskEngine(
            self.mt5
        )

        self.models = {}

        try:

            self.orchestrator = (
                AITradeOrchestrator(
                    self.mt5,
                    self.data,
                    self.risk,
                    self.models
                )
            )

        except Exception:

            logger.exception(
                "AI orchestrator initialization failed."
            )

            return False

        logger.info(
            "AI systems initialized."
        )

        return True

    # --------------------------------------------------------
    # START GUI
    # --------------------------------------------------------

    def start_gui(self):

        logger.info(
            "Starting desktop interface..."
        )

        app = QApplication.instance()

        if app is None:

            app = QApplication(
                sys.argv
            )

        app.setApplicationName(
            "Adaptive AI MT5 Trader"
        )

        app.setStyle(
            "Fusion"
        )

        # Prevent the application from attempting
        # to trade simply because the GUI opened.
        config["live_trading"] = bool(
            config.get(
                "live_trading",
                False
            )
        )

        try:

            window = TerminalGUI()

            # Give GUI access to the same core objects.
            if hasattr(window, "mt5"):
                window.mt5 = self.mt5

            if hasattr(window, "data_eng"):
                window.data_eng = self.data

            if hasattr(window, "risk_eng"):
                window.risk_eng = self.risk

            if hasattr(window, "models"):
                window.models = self.models

            if hasattr(window, "orchestrator"):
                window.orchestrator = (
                    self.orchestrator
                )

            window.show()

            self.started = True

            logger.info(
                "Desktop application started successfully."
            )

            exit_code = app.exec()

            return exit_code

        except Exception:

            logger.exception(
                "Fatal GUI startup error."
            )

            self.show_fatal_error(
                traceback.format_exc()
            )

            return 1

    # --------------------------------------------------------
    # ERROR WINDOW
    # --------------------------------------------------------

    @staticmethod
    def show_fatal_error(error_text):

        try:

            app = QApplication.instance()

            if app is None:

                app = QApplication(
                    sys.argv
                )

            QMessageBox.critical(
                None,
                "AI Trader Startup Error",
                "The application could not start.\n\n"
                "Check the terminal/log file for the "
                "full traceback.\n\n"
                + error_text[-5000:]
            )

        except Exception:

            print(
                "\n========== FATAL ERROR ==========\n"
            )

            print(error_text)

    # --------------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------------

    def shutdown(self):

        logger.info(
            "Shutting down AI trading system..."
        )

        try:

            if self.orchestrator is not None:

                self.orchestrator.stop()

        except Exception:

            logger.exception(
                "Orchestrator shutdown error."
            )

        try:

            if self.mt5 is not None:

                mt5.shutdown()

                logger.info(
                    "MT5 connection closed."
                )

        except Exception:

            logger.exception(
                "MT5 shutdown error."
            )

        self.started = False

        logger.info(
            "Application shutdown complete."
        )

    # --------------------------------------------------------
    # COMPLETE BOOT
    # --------------------------------------------------------

    def boot(self):

        print()
        print("=" * 65)
        print("   ADAPTIVE AI MT5 TRADING SYSTEM")
        print("=" * 65)
        print()

        logger.info(
            "Beginning application boot sequence..."
        )

        # 1. Validate code structure.
        if not self.validate_components():

            self.show_fatal_error(
                "Required application components are missing.\n\n"
                "This usually means a previous code part was "
                "not pasted completely or contains a syntax error."
            )

            return 1

        # 2. Validate configuration.
        if not self.validate_config():

            self.show_fatal_error(
                "Configuration validation failed."
            )

            return 1

        # 3. Connect MT5.
        if not self.initialize_mt5():

            self.show_fatal_error(
                "Could not connect to MetaTrader 5.\n\n"
                "Make sure the MT5 desktop terminal is installed "
                "and logged into the desired account."
            )

            return 1

        # 4. Initialize AI.
        if not self.initialize_ai():

            self.show_fatal_error(
                "AI subsystem initialization failed."
            )

            self.shutdown()

            return 1

        # 5. Start GUI.
        try:

            return self.start_gui()

        finally:

            self.shutdown()


# ============================================================
# GLOBAL EXCEPTION HANDLER
# ============================================================

def global_exception_handler(
    exc_type,
    exc_value,
    exc_traceback
):

    if issubclass(
        exc_type,
        KeyboardInterrupt
    ):

        sys.__excepthook__(
            exc_type,
            exc_value,
            exc_traceback
        )

        return

    logger.critical(
        "UNHANDLED EXCEPTION",
        exc_info=(
            exc_type,
            exc_value,
            exc_traceback
        )
    )

    print(
        "\n========== UNHANDLED EXCEPTION ==========\n"
    )

    traceback.print_exception(
        exc_type,
        exc_value,
        exc_traceback
    )


sys.excepthook = (
    global_exception_handler
)


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():

    runtime = ApplicationRuntime()

    try:

        return runtime.boot()

    except KeyboardInterrupt:

        logger.info(
            "Application interrupted by user."
        )

        runtime.shutdown()

        return 0

    except Exception:

        error_text = traceback.format_exc()

        logger.critical(
            "Fatal boot failure:\n%s",
            error_text
        )

        runtime.shutdown()

        runtime.show_fatal_error(
            error_text
        )

        return 1


# ============================================================
# START PROGRAM
# ============================================================

if __name__ == "__main__":

    exit_code = main()

    sys.exit(
        exit_code
    )

# ============================================================
# FINAL APPLICATION ENTRY POINT
# ============================================================

def main():
    print("=" * 60)
    print("   ADAPTIVE AI MT5 TRADING TERMINAL")
    print("=" * 60)

    try:
        print("[1/4] Loading configuration...")

        try:
            cfg = load_config()
        except Exception as e:
            print(f"[WARNING] Config load failed: {e}")
            cfg = {}

        print("[2/4] Initializing MT5...")

        # Reuse existing MT5 engine if available.
        mt5_engine = None

        if "MT5Engine" in globals():
            mt5_engine = MT5Engine()

            try:
                connected = mt5_engine.connect()
            except Exception as e:
                print(f"[WARNING] MT5 connection error: {e}")
                connected = False

            if connected:
                print("[OK] MT5 connected.")
            else:
                print("[WARNING] MT5 not connected.")
                print("        Start/login to MetaTrader 5 first.")

        print("[3/4] Starting desktop interface...")

        # Use whichever GUI class actually exists.
        gui_class = None

        if "TerminalGUI" in globals():
            gui_class = TerminalGUI

        elif "MainWindow" in globals():
            gui_class = MainWindow

        if gui_class is None:
            raise RuntimeError(
                "No GUI class found. Expected TerminalGUI or MainWindow."
            )

        app = QApplication.instance()

        if app is None:
            app = QApplication(sys.argv)

        app.setApplicationName(
            "Adaptive AI MT5 Trader"
        )

        app.setStyle("Fusion")

        window = gui_class()

        # Pass MT5 engine into GUI when supported.
        if mt5_engine is not None:

            for attribute in (
                "mt5",
                "mt5_engine",
                "engine"
            ):
                if hasattr(window, attribute):
                    try:
                        setattr(
                            window,
                            attribute,
                            mt5_engine
                        )
                    except Exception:
                        pass

        print("[4/4] Launching GUI...")
        print()
        print(">>> APPLICATION STARTED <<<")
        print()

        window.show()

        return app.exec()

    except Exception as e:

        print()
        print("=" * 60)
        print("APPLICATION STARTUP ERROR")
        print("=" * 60)
        print()
        print(str(e))
        print()

        traceback.print_exc()

        try:
            input(
                "\nPress ENTER to close..."
            )
        except Exception:
            pass

        return 1


# ============================================================
# FINAL APPLICATION ENTRY POINT
# ============================================================

def main():
    print("=" * 60)
    print("   ADAPTIVE AI MT5 TRADING TERMINAL")
    print("=" * 60)

    try:
        print("[1/4] Loading configuration...")

        try:
            cfg = load_config()
        except Exception as e:
            print(f"[WARNING] Config load failed: {e}")
            cfg = {}

        print("[2/4] Initializing MT5...")

        # Reuse existing MT5 engine if available.
        mt5_engine = None

        if "MT5Engine" in globals():
            mt5_engine = MT5Engine()

            try:
                connected = mt5_engine.connect()
            except Exception as e:
                print(f"[WARNING] MT5 connection error: {e}")
                connected = False

            if connected:
                print("[OK] MT5 connected.")
            else:
                print("[WARNING] MT5 not connected.")
                print("        Start/login to MetaTrader 5 first.")

        print("[3/4] Starting desktop interface...")

        # Use whichever GUI class actually exists.
        gui_class = None

        if "TerminalGUI" in globals():
            gui_class = TerminalGUI

        elif "MainWindow" in globals():
            gui_class = MainWindow

        if gui_class is None:
            raise RuntimeError(
                "No GUI class found. Expected TerminalGUI or MainWindow."
            )

        app = QApplication.instance()

        if app is None:
            app = QApplication(sys.argv)

        app.setApplicationName(
            "Adaptive AI MT5 Trader"
        )

        app.setStyle("Fusion")

        window = gui_class()

        # Pass MT5 engine into GUI when supported.
        if mt5_engine is not None:

            for attribute in (
                "mt5",
                "mt5_engine",
                "engine"
            ):
                if hasattr(window, attribute):
                    try:
                        setattr(
                            window,
                            attribute,
                            mt5_engine
                        )
                    except Exception:
                        pass

        print("[4/4] Launching GUI...")
        print()
        print(">>> APPLICATION STARTED <<<")
        print()

        window.show()

        return app.exec()

    except Exception as e:

        print()
        print("=" * 60)
        print("APPLICATION STARTUP ERROR")
        print("=" * 60)
        print()
        print(str(e))
        print()

        traceback.print_exc()

        try:
            input(
                "\nPress ENTER to close..."
            )
        except Exception:
            pass

        return 1


# ============================================================
# SINGLE ENTRY POINT
# ============================================================

if __name__ == "__main__":
    sys.exit(main())
#=================================================
# END PART 10
# ============================================================
