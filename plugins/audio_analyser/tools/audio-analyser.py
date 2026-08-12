from collections.abc import Generator
from io import BytesIO
from typing import Any

import json
import requests
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

class AudioAnalyserTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        try:
            # get credentials
            dify_base_url = self.runtime.credentials.get("dify_base_url")

            # string -> dict
            payload_str = tool_parameters.get("payload")

            if not payload_str:
                yield self.create_text_message(
                    "Payload is empty"
                )
                return

            audio_files = json.loads(payload_str)

            if not audio_files:
                yield self.create_text_message(
                    "No audio files provided"
                )
                return

            audio = audio_files[0]

            audio_name = audio["filename"]
            audio_url = audio["url"]

            response = requests.get(
                f"{dify_base_url}{audio_url}",
                timeout=60
            )

            if not response.ok:
                raise Exception(
                    f"Bad response: {response.status_code}"
                )

            audio_bytes = BytesIO(response.content)

            # load audio
            y, sr = librosa.load(audio_bytes, sr=None)

            # spectrogram
            D = librosa.amplitude_to_db(
                np.abs(librosa.stft(y)),
                ref=np.max
            )

            fig = plt.figure(figsize=(12, 6))

            librosa.display.specshow(
                D,
                sr=sr,
                x_axis="time",
                y_axis="log"
            )

            plt.colorbar(format="%+2.0f dB")
            plt.title("Spectrogram")

            # save pdf
            buf = BytesIO()

            plt.savefig(
                buf,
                format="pdf",
                bbox_inches="tight",
                dpi=300
            )

            buf.seek(0)

            plt.close(fig)

            # return file
            yield self.create_blob_message(
                blob=buf.getvalue(),
                meta={
                    "mime_type": "application/pdf",
                    "filename": "audio_waveform.pdf",
                }
            )

        except Exception as e:
            yield self.create_text_message(
                f"Помилка: {str(e)}"
            )
