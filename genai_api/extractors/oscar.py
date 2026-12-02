from dataclasses import dataclass
import requests
from genai_api.core.config import settings


@dataclass(frozen=True)
class OSCARService:
    access_token: str
    endpoint: str
    service_name: str
    timeout_seconds: int

    @classmethod
    def from_env(cls) -> "OSCARService":
        endpoint = settings.oscar_endpoint.rstrip("/")
        service_name = settings.oscar_doc_extractor_service_name
        access_token = settings.oscar_doc_extractor_service_token
        missing = [
            name
            for name, value in (
                ("access_token", access_token),
                ("endpoint", endpoint),
                ("service_name", service_name),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                f"Missing OSCAR configuration: {', '.join(missing)}"
            )
        if (
            settings.oscar_request_timeout_seconds <= 0
        ):
            raise RuntimeError(
                "[OSCAR] timeout_seconds must be greater than zero"
            )

        oscar = cls(
            access_token=access_token,
            endpoint=endpoint,
            service_name=service_name,
            timeout_seconds=settings.oscar_request_timeout_seconds,
        )
        return oscar

    def call_as_exposed_service(self, content: bytes) -> str:
        """Call the OSCAR service to convert a document to Markdown."""
        return convert_to_markdown_oscar_exposed(content, self)

    def call_as_sync_service(self, content: bytes) -> str:
        """Call the OSCAR service to convert a document to Markdown."""
        return convert_to_markdown_oscar_sync(content, self)


def oscar_document_extractor(
    content: bytes
) -> str:
    """Convert an uploaded document to Markdown using the OSCAR service."""
    oscar = OSCARService.from_env()
    return oscar.call_as_sync_service(content)


def convert_to_markdown_oscar_sync(
    content: bytes, oscar: OSCARService
) -> str:
    """Convert an uploaded document to Markdown using the OSCAR synchronous service."""
    response = requests.post(
        f"{oscar.endpoint}/run/{oscar.service_name}",
        data=content,
        headers={
            "Authorization": f"Bearer {oscar.access_token}",
            "Content-Type": "application/octet-stream",
        },
        verify=oscar.endpoint.startswith("https://"),
        timeout=oscar.timeout_seconds,
    )
    response.raise_for_status()
    return response.text

def convert_to_markdown_oscar_exposed(
    content: bytes, oscar: OSCARService
) -> str:
    """Convert an uploaded document to Markdown using service server deployed in OSCAR."""
    exposedEndpoint =  oscar.endpoint.replace("https://", f"https://{oscar.service_name}.").replace("http://", f"http://{oscar.service_name}.")
    response = requests.post(
        exposedEndpoint,
        data=content,
        headers={
            "Authorization": f"Bearer {oscar.access_token}",
            "Content-Type": "application/octet-stream",
        },
        verify=exposedEndpoint.startswith("https://"),
        timeout=oscar.timeout_seconds,
    )
    response.raise_for_status()
    return response.text