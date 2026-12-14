"""Logger Utils.

Level: DEBUG, INFO, WARNING, ERROR, CRITICAL.

Logging has inner const values for 5 levels:
DEBUG: 10; INFO: 20; WARNING: 30; ERROR: 40; CRITICAL: 50.

DEBUG:      Set this for debug, e.g. print out very detailed io data and
            connection status.
INFO:       Set this for normal info, e.g. app close, camera type, current ip, etc.
WARNING:    Set this for warning messages, e.g. use fake data of depth image or
            fake intrinsic camera params for testing, deprecated api, etc.
ERROR:      Set this for error message, at the time when program running should
            not stop. Use `raise xxxError` methods when you think it should
            stop and add one-line of ERROR log before `raise`.
CRITICAL:   We now have no idea to use this. Just for placeholder and consistency
            with standard logging module.

Author: Chongzhao Mao, Lingxiao Song

Provenance:
    Internal source: archived NOE extraction (F090).
    Source SHA256: 1e7b4cd1656f587cf5b7aa3cf7d46caa2146ebb025811ada6e7c8877efc87acb.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F090 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import datetime
import logging
import os
import sys
import time

import colorlog

log_format = "[%(asctime)s] [%(levelname)s][%(name)s] %(message)s"
fvr_formatter = logging.Formatter(log_format)

log_format_color = (
    "[%(asctime)s] [%(log_color)s%(levelname)s%(reset)s] [%(name)s] %(message)s"
)
fvr_formatter_with_color = colorlog.ColoredFormatter(
    log_format_color,
    log_colors={
        "DEBUG": "cyan",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "red,bg_white",
    },
)

# Logging level dictionary: str - int pairs
# Specify str level in lower case, the dict can map to logging
#       inner const values.
level_dict = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


def timestamp(unit="S"):
    """Time Stamp Function, give back a formatted time in string.

    Returns:
        st: time in string, with format like '2012-12-15 01:21:05'

    Provenance:
        Extracted from archived NOE source::timestamp; see module provenance (F090).
    """
    ts = time.time()
    if unit == "S":
        st = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d_%H-%M-%S")
    elif unit == "M":
        st = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d_%H-%M")
    else:
        raise ValueError
    return st


class Logging:
    # Try not to modify this value
    """Retain the source ``Logging`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::Logging; see module provenance (F090).
    """

    APP_NAME = "FVR"

    @staticmethod
    def _infer_log_level(level):
        """Convert input level into logging module needed const int.

        Provenance:
            Extracted from archived NOE source::Logging._infer_log_level; see module provenance
            (F090).
        """
        if isinstance(level, str):
            level = level_dict.get(level.lower())
            assert level is not None
        elif isinstance(level, int):
            assert level in level_dict.values()
        else:
            raise RuntimeError(
                "[ERROR][LoggingCheck] undefined level type: ", type(level)
            )
        return level

    @staticmethod
    def _fvr_has_console_handler() -> bool:
        """True if the FVR app logger has a StreamHandler (stdout/stderr), not file-only.

        Provenance:
            Extracted from archived NOE source::Logging._fvr_has_console_handler; see module
            provenance (F090).
        """
        app = logging.getLogger(Logging.APP_NAME)
        return any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in app.handlers
        )

    @staticmethod
    def _ensure_fvr_console() -> None:
        """Guarantee FVR can emit ``FVR.*`` child logs.

        ``init_app_logger`` sets ``FVR.propagate = False``. If FVR has no console
        handler (e.g. ``init_lib_logger`` ran before ``init_app_logger``, or only
        a FileHandler exists), child records are dropped on FVR with no output.

        Provenance:
            Extracted from archived NOE source::Logging._ensure_fvr_console; see module provenance
            (F090).
        """
        if Logging._fvr_has_console_handler():
            return
        Logging.init_app_logger(level="info", console_level="info")

    @staticmethod
    def remove_useless_log():
        """Retain the source ``Logging.remove_useless_log`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Logging.remove_useless_log; see module provenance
            (F090).
        """
        logging.getLogger("matplotlib").setLevel(logging.ERROR)
        logging.getLogger("matplotlib.pyplot").setLevel(logging.ERROR)
        logging.getLogger("OpenGL").setLevel(logging.ERROR)
        logging.getLogger("ursecmon").setLevel(logging.ERROR)
        logging.getLogger("urx").setLevel(logging.ERROR)
        logging.getLogger("PIL").setLevel(logging.ERROR)
        logging.getLogger("pymodbus.logging").setLevel(logging.ERROR)
        logging.getLogger("pymongo").setLevel(logging.ERROR)
        logging.getLogger("urllib3").setLevel(logging.ERROR)
        logging.getLogger("python_multipart").setLevel(logging.ERROR)
        logging.getLogger("openai").setLevel(logging.ERROR)
        logging.getLogger("httpcore").setLevel(logging.ERROR)
        logging.getLogger("httpx").setLevel(logging.ERROR)
        # DeepSpeed re-applies setLevel(INFO) at import time, and per-rank
        Logging._enforce_min_level("DeepSpeed", logging.WARNING)
        Logging._enforce_min_level("torch.distributed.checkpoint", logging.WARNING)
        Logging._enforce_min_level("datasets", logging.WARNING)
        Logging._drop_root_records_from_path("_distutils/spawn.py")

    @staticmethod
    def _drop_root_records_from_path(pathname_suffix: str) -> None:
        """Attach a Filter on the *root* logger that drops any log record
        whose ``record.pathname`` ends with ``pathname_suffix``. Idempotent.

        Provenance:
            Extracted from archived NOE source::Logging._drop_root_records_from_path; see module
            provenance (F090).
        """
        root = logging.getLogger()
        marker = f"_fvr_drop_path::{pathname_suffix}"
        if any(getattr(f, "_fvr_marker", None) == marker for f in root.filters):
            return
        flt = logging.Filter()
        flt._fvr_marker = marker  # type: ignore[attr-defined]
        flt.filter = (  # type: ignore[assignment]
            lambda record, _suf=pathname_suffix: (
                not (record.pathname or "").endswith(_suf)
            )
        )
        root.addFilter(flt)

    @staticmethod
    def _enforce_min_level(logger_name: str, min_level: int) -> None:
        """Pin ``logger_name`` to ``>= min_level`` even if a third-party lib
        later resets ``logger.setLevel`` back to a more verbose value (e.g.
        ``import deepspeed`` resets the ``DeepSpeed`` logger to INFO).

        Idempotent: re-attaching the same filter is a no-op.

        Provenance:
            Extracted from archived NOE source::Logging._enforce_min_level; see module provenance
            (F090).
        """
        lg = logging.getLogger(logger_name)
        lg.setLevel(min_level)
        if any(getattr(f, "_fvr_min_level", None) == min_level for f in lg.filters):
            return
        flt = logging.Filter()
        flt._fvr_min_level = min_level  # type: ignore[attr-defined]
        flt.filter = lambda record, _lvl=min_level: record.levelno >= _lvl  # type: ignore[assignment]
        lg.addFilter(flt)

    @staticmethod
    def init_basic(level=logging.DEBUG):
        """Initialize a basic logger for examples.

        After Logging.init_basic(level=level), user can enable logging functionality
        in example usage. Note that file is not supported in example case now.

        Args:
            level: (optional) str or int, logging level. It will be converted into
                logging int for use. By default in DEBUG mode. It should be any
                key (upper or lower case) or value of level_dict at beginning of
                this file.

        Provenance:
            Extracted from archived NOE source::Logging.init_basic; see module provenance (F090).
        """
        Logging.remove_useless_log()
        logging.basicConfig(level=Logging._infer_log_level(level), format=log_format)
        exclude_filter = ExcludeFilter(name=Logging.APP_NAME)
        for handler in logging.root.handlers:
            handler.addFilter(exclude_filter)

    @staticmethod
    def init_lib_logger(name, level=logging.DEBUG, rank0_only=False):
        """Initialize logger for lib modules.
        Args:
            name: string, lib name wanted for logger, mostly class name.
            level: (optional) str or int, logging level. It will be converted into
                logging int for use. By default in DEBUG mode. It should be any
                key (upper or lower case) or value of level_dict at beginning of
                this file.
            rank0_only: (optional) bool, if True, return a ``_Rank0LogProxy``
                that only logs on rank 0. Default is False.

        Returns:
            Logger or _Rank0LogProxy instance.

        Provenance:
            Extracted from archived NOE source::Logging.init_lib_logger; see module provenance
            (F090).
        """
        Logging._ensure_fvr_console()
        log_level = Logging._infer_log_level(level)
        full_name = Logging.APP_NAME + "." + name

        if rank0_only:
            return _Rank0LogProxy(full_name, log_level)

        logger = logging.getLogger(full_name)
        logger.setLevel(log_level)
        logger.disabled = False
        logger.propagate = True
        return logger

    @staticmethod
    def init_app_logger(
        level=logging.DEBUG,
        file_level=logging.DEBUG,
        file_name=None,
        console_level=logging.DEBUG,
    ):
        """Initialize logger for app or examples to run.

        Mostly at beginning of the file for clarity. The function should be called
        before any library logger is initialized. It defines logging format for
        whole logging system.

        Args:
            level: (optional) str or int, logging level. It will be converted into
                logging int for use. By default in DEBUG mode. It should be any
                key (upper or lower case) or value of level_dict at beginning of
                this file.
            file_level: same to level. It is used to specify level to write log into
                logging file.
            file_name: (optional) str, logging file name. By default, set it to None
                to disable write log into file.
            console_level: same to level. It is used to specify level to print on
                console (terminal).

        Returns:
            logger: Logger instance.

        Provenance:
            Extracted from archived NOE source::Logging.init_app_logger; see module provenance
            (F090).
        """

        Logging.init_basic(level=console_level)
        logger = logging.getLogger(name=Logging.APP_NAME)
        logger.setLevel(Logging._infer_log_level(level))
        logger.disabled = False
        logger.propagate = False

        # create filter
        flter = logging.Filter(Logging.APP_NAME)

        # avoid adding duplicate StreamHandlers on repeated calls
        has_stream = any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in logger.handlers
        )
        if not has_stream:
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(Logging._infer_log_level(console_level))
            ch.setFormatter(fvr_formatter_with_color)
            ch.addFilter(flter)
            logger.addHandler(ch)

        # create file handler
        if file_name:
            fh = logging.FileHandler(file_name)
            fh.setLevel(Logging._infer_log_level(file_level))
            fh.setFormatter(fvr_formatter)
            fh.addFilter(flter)
            logger.addHandler(fh)
        return logger

    def info(*args):
        """Log info level messages in root.

        The messages logged by info can be save in file in app case.

        Usage:
            Logging.info('your msgs')

        Provenance:
            Extracted from archived NOE source::Logging.info; see module provenance (F090).
        """
        logging.getLogger(Logging.APP_NAME).info(*args)

    def debug(*args):
        """Log debug level messages in root.

        The messages logged can be save in file in app case.

        Usage:
            Logging.debug('your msgs')

        Provenance:
            Extracted from archived NOE source::Logging.debug; see module provenance (F090).
        """
        logging.getLogger(Logging.APP_NAME).debug(*args)

    def warning(*args):
        """Log debug level messages in root.

        The messages logged can be save in file in app case.

        Usage:
            Logging.warning('your msgs')

        Provenance:
            Extracted from archived NOE source::Logging.warning; see module provenance (F090).
        """
        logging.getLogger(Logging.APP_NAME).warning(*args)

    def error(*args):
        """Log error level messages in root.

        The messages logged can be save in file in app case.

        Usage:
            Logging.error('your msgs')

        Provenance:
            Extracted from archived NOE source::Logging.error; see module provenance (F090).
        """
        logging.getLogger(Logging.APP_NAME).error(*args)

    def print(*args):
        """Print messages in console, with timestamp consistent with logger.

        The messages printed will not be saved in file.

        Usage:
            Logging.print('your msgs')

        Provenance:
            Extracted from archived NOE source::Logging.print; see module provenance (F090).
        """
        print("[" + timestamp() + "]", *args)

    @staticmethod
    def init_file_logger(name, file_name, level=logging.DEBUG):
        """Initialize a logger which write log into file.

        Args:
            name: string, logger identifier. Note: if multiple loggers initialized
                 with the same name and different log file, log info will be printed
                 to multiple files simutaneously.
            file_name: string, log file name.
            level: (optional) str or int, logging level. Only log with level higher
                 than this value will be logged.

        Provenance:
            Extracted from archived NOE source::Logging.init_file_logger; see module provenance
            (F090).
        """
        logger = logging.getLogger(name)
        logger.setLevel(Logging._infer_log_level(level))
        init_fh = True
        if logger.hasHandlers():
            for handle in logger.handlers:
                if (
                    isinstance(handle, logging.FileHandler)
                    and os.path.abspath(file_name) == handle.baseFilename
                ):
                    init_fh = False
                    break
        if init_fh:
            fh = logging.FileHandler(file_name)
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(fvr_formatter)
            logger.addHandler(fh)
        return logger

    @staticmethod
    def init_filter_logger(
        file_name,
        logger=None,
        level=logging.DEBUG,
        logger_name="",
        include_contents=[],
        exclude_contents=[],
    ):
        """Retain the source ``Logging.init_filter_logger`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::Logging.init_filter_logger; see module provenance
            (F090).
        """
        if not logger:
            logger = logging.getLogger()

        # create filter
        flter = ContentFilter(logger_name, include_contents, exclude_contents)

        # create file handler
        fh = logging.FileHandler(file_name)
        fh.setLevel(Logging._infer_log_level(level))
        fh.setFormatter(fvr_formatter)
        fh.addFilter(flter)
        logger.addHandler(fh)

        return logger


class _Rank0LogProxy:
    """Lightweight proxy that logs through the FVR app logger on rank 0 only.

    Provenance:
        Extracted from archived NOE source::_Rank0LogProxy; see module provenance (F090).
    """

    def __init__(self, name: str, level: int = logging.DEBUG):
        """Retain the source ``_Rank0LogProxy.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.__init__; see module provenance
            (F090).
        """
        self.name = name
        self._level = level

    @staticmethod
    def _is_rank0() -> bool:
        """Retain the source ``_Rank0LogProxy._is_rank0`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy._is_rank0; see module provenance
            (F090).
        """
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                return dist.get_rank() == 0
        except Exception:
            pass
        # Fallback when torch.distributed isn't initialized yet (e.g. logs
        # emitted before init_process_group). Honor the launcher-provided env
        # vars so rank0_only loggers don't 16x-spam during early startup.
        for _env in ("RANK", "LOCAL_RANK", "PMI_RANK", "OMPI_COMM_WORLD_RANK"):
            _val = os.environ.get(_env)
            if _val is not None and _val.strip() != "":
                try:
                    return int(_val) == 0
                except ValueError:
                    continue
        return True

    def _log(self, level: int, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy._log`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy._log; see module provenance (F090).
        """
        if level < self._level:
            return
        # WARNING and above must always surface (errors on non-rank0 ranks
        # are easy to silently lose otherwise, e.g. a rank-7 model-init
        # failure shows up only as a launcher SIGKILL with no traceback).
        if level < logging.WARNING and not self._is_rank0():
            return
        app = logging.getLogger(Logging.APP_NAME)
        exc_info = kwargs.get("exc_info")
        if exc_info is True:
            exc_info = sys.exc_info()
        elif exc_info is False:
            exc_info = None
        record = app.makeRecord(
            self.name,
            level,
            "(proxy)",
            0,
            msg,
            args,
            exc_info,
        )
        app.handle(record)

    def debug(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.debug`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.debug; see module provenance (F090).
        """
        self._log(logging.DEBUG, msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.info`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.info; see module provenance (F090).
        """
        self._log(logging.INFO, msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.warning`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.warning; see module provenance
            (F090).
        """
        self._log(logging.WARNING, msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.error`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.error; see module provenance (F090).
        """
        self._log(logging.ERROR, msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.critical`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.critical; see module provenance
            (F090).
        """
        self._log(logging.CRITICAL, msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        """Retain the source ``_Rank0LogProxy.exception`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_Rank0LogProxy.exception; see module provenance
            (F090).
        """
        kwargs["exc_info"] = kwargs.get("exc_info", True)
        self._log(logging.ERROR, msg, *args, **kwargs)


class ExcludeFilter(logging.Filter):
    """Exclude instances with specified logger name.

    Provenance:
        Extracted from archived NOE source::ExcludeFilter; see module provenance (F090).
    """

    def __init__(self, name=""):
        """Initialize with the name of the logger which, together with its
        children, will have its events dropped from the filter.

        If no name is specified, allow every event.

        Provenance:
            Extracted from archived NOE source::ExcludeFilter.__init__; see module provenance
            (F090).
        """
        self.name = name
        self.nlen = len(name)

    def filter(self, record):
        """Determine if the specified record is to be logged.

        Provenance:
            Extracted from archived NOE source::ExcludeFilter.filter; see module provenance (F090).
        """
        if self.nlen == 0:
            return True
        elif self.name == record.name[: self.nlen]:
            return False
        return True


class ContentFilter(logging.Filter):
    """Filter instances with specified logger name and content.

    Provenance:
        Extracted from archived NOE source::ContentFilter; see module provenance (F090).
    """

    def __init__(self, logger_name="", include_contents=[], exclude_contents=[]):
        """Args:
            logger_name: string, logger name. Only records below the specified logger name
                will be passed.
            content: list of string, the required contents to be filtered.
            exclude: list of string, the contents to be excluded.

        Provenance:
            Extracted from archived NOE source::ContentFilter.__init__; see module provenance
            (F090).
        """
        super(ContentFilter, self).__init__(logger_name)
        self.include_contents = include_contents
        self.exclude_contents = exclude_contents

    def filter(self, record):
        """Retain the source ``ContentFilter.filter`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ContentFilter.filter; see module provenance (F090).
        """
        if not super(ContentFilter, self).filter(record):
            return False
        if record.msg:
            for content in self.include_contents:
                if content not in record.getMessage():
                    return False
            for content in self.exclude_contents:
                if content in record.getMessage():
                    return False
            return True
        else:  # empty record
            return not self.include_contents
