import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import logging

logger = logging.getLogger(__name__)

class ChEMBLClient:
    """Robust ChEMBL API client with retries, rate limiting, and pagination."""

    BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"

    def __init__(self, timeout=30, max_retries=5, backoff_factor=2, rate_limit=0.2):
        self.timeout = timeout
        self.rate_limit = rate_limit
        self._last_request = 0

        self.session = requests.Session()
        retries = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        adapter = HTTPAdapter(max_retries=retries)
        self.session.mount('https://', adapter)
        self.session.mount('http://', adapter)

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()

    def get(self, endpoint, params=None):
        self._rate_limit()
        url = f"{self.BASE_URL}/{endpoint}.json"
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {url} — {e}")
            raise

    def post(self, endpoint, data=None):
        self._rate_limit()
        url = f"{self.BASE_URL}/{endpoint}.json"
        try:
            resp = self.session.post(url, json=data, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"POST failed: {url} — {e}")
            raise
