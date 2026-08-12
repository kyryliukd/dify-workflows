import asyncio
import io
import json
import mimetypes
import os
import zipfile
from collections.abc import Generator
from typing import Any

import httpx

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage


class UploadFilesPluginTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        
        files_json = tool_parameters.get("files_json")

        if not files_json:
            yield self.create_text_message(
                "files_json is required"
            )
            return
        
        try:
            payload = json.loads(files_json)
        except Exception as e:
            yield self.create_text_message(
                f"Invalid JSON: {str(e)}"
            )
            return

        zips = payload

        credentials = self.runtime.credentials

        base_url = credentials.get("dify_base_url")
        dataset_id = credentials.get("dataset_id")
        api_key = credentials.get("dataset_api_key")

        results = asyncio.run(
            self.process_zips(
                zips=zips,
                base_url=base_url,
                dataset_id=dataset_id,
                api_key=api_key
            )
        )

        yield self.create_json_message({
            "results": results
        })


    async def process_zips(
        self,
        zips,
        base_url,
        dataset_id,
        api_key
    ):
        results = []

        async with httpx.AsyncClient() as client:

            for zip_data in zips:

                zipname = zip_data["filename"]
                zip_url = zip_data["url"]

                full_url = f"{base_url}{zip_url}"

                try:
                    response = await client.get(
                        full_url,
                        timeout=30
                    )

                    if response.status_code != 200:
                        results.append({
                            "zip": zipname,
                            "error": f"Download failed: {response.status_code}"
                        })
                        continue

                    if "zip" not in zip_data["mime_type"]:
                        results.append({
                            "zip": zipname,
                            "error": "File is not ZIP"
                        })
                        continue

                    zip_buffer = io.BytesIO(response.content)

                    with zipfile.ZipFile(zip_buffer, "r") as zip_ref:

                        tasks = []
                        task_names = []

                        for file_info in zip_ref.infolist():

                            if file_info.is_dir():
                                continue

                            file_name = os.path.basename(
                                file_info.filename
                            )

                            if not file_name:
                                continue

                            file_content = zip_ref.read(
                                file_info.filename
                            )

                            mime_type = (
                                mimetypes.guess_type(file_name)[0]
                                or "application/octet-stream"
                            )

                            task_names.append(file_name)

                            tasks.append(
                                client.post(
                                    f"{base_url}/v1/datasets/{dataset_id}/document/create_by_file",
                                    headers={
                                        "Authorization": f"Bearer {api_key}"
                                    },
                                    files={
                                        "file": (
                                            file_name,
                                            file_content,
                                            mime_type
                                        )
                                    },
                                    data={
                                        "indexing_technique": "economy"
                                    },
                                    timeout=60
                                )
                            )

                        responses = await asyncio.gather(
                            *tasks,
                            return_exceptions=True
                        )

                        for file_name, response in zip(
                            task_names,
                            responses
                        ):

                            if isinstance(response, Exception):
                                results.append({
                                    "zip": zipname,
                                    "file": file_name,
                                    "error": str(response)
                                })

                                continue

                            results.append({
                                "zip": zipname,
                                "file": file_name,
                                "kb_status": response.status_code,
                                "kb_response": response.text
                            })

                except zipfile.BadZipFile:
                    results.append({
                        "zip": zipname,
                        "error": "Invalid ZIP archive"
                    })

                except Exception as e:
                    results.append({
                        "zip": zipname,
                        "error": str(e)
                    })

        return results

        
