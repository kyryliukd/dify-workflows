import ast
from collections.abc import Generator
from pathlib import Path
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

from utils import main

class TtsTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        try:
            array_str = tool_parameters.get("phonemes")

            if not array_str:
                yield self.create_text_message(
                    "Array is empty"
                )
                return
            
            phones = ast.literal_eval(array_str)

            print(f"-> Фонеми: {phones}")

            # Генерація аудіо
            main.main(phones)

            # Шлях до файлу
            root_dir = Path(__file__).parent.parent
            after_path = root_dir / "audio" / "audio_enhanced.wav"

            # Перевіряємо, чи файл дійсно створився
            if not after_path.exists():
                yield self.create_text_message("Помилка: Файлу аудіо не знайдено після генерації.")
                return

            # Читаємо файл як бінарні дані та повертаємо
            with open(after_path, "rb") as f:
                audio_bytes = f.read()

            yield self.create_blob_message(
                blob=audio_bytes,
                meta={
                    "mime_type": "audio/wav",
                    "filename": "audio_enhanced.wav",
                }
            )

        except Exception as e:
            yield self.create_text_message(
                f"Помилка: {str(e)}"
            )