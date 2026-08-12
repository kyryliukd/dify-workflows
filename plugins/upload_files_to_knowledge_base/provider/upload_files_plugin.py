from typing import Any

from dify_plugin import ToolProvider
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

import requests


class UploadFilesPluginProvider(ToolProvider):
    
    def _validate_credentials(self, credentials: dict[str, Any]) -> None:
        """
        Validate provider credentials.
        """

        dify_base_url = credentials.get("dify_base_url")
        dataset_id = credentials.get("dataset_id")
        dataset_api_key = credentials.get("dataset_api_key")

        if not dify_base_url:
            raise ToolProviderCredentialValidationError(
                "Dify base url is required."
            )

        if not dataset_id:
            raise ToolProviderCredentialValidationError(
                "Dataset ID is required."
            )

        if not dataset_api_key:
            raise ToolProviderCredentialValidationError(
                "Dataset API key is required."
            )

        try:
            response = requests.get(
                f"{dify_base_url}/v1/datasets/{dataset_id}",
                headers={
                    "Authorization": f"Bearer {dataset_api_key}"
                },
                timeout=15
            )

            if response.status_code != 200:
                raise ToolProviderCredentialValidationError(
                    f"Invalid credentials: {response.text}"
                )

        except requests.RequestException as e:
            raise ToolProviderCredentialValidationError(
                f"Connection failed: {str(e)}"
            ) from e