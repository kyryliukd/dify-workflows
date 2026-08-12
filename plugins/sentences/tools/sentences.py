import json
from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage
import psycopg2
from utils.db_utils import save_sentences_batch

class SentencesTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        """
        Головний метод для збереження масиву речень
        data приходить як JSON стрічка
        """
        # Отримуємо параметри
        user_id = tool_parameters.get("user_id", "")
        data_string = tool_parameters.get("data", "")
       
        # Парсимо JSON стрічку
        try:
            data = json.loads(data_string)
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON format in 'data' parameter: {str(e)}"
            yield self.create_text_message(f"{error_msg}")
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "received_data": data_string[:200]  # перші 200 символів для діагностики
            })
            return
       
        # Перевіряємо, чи data є списком
        if not isinstance(data, list):
            error_msg = "Invalid data format: parsed JSON must be an array"
            yield self.create_text_message(f"{error_msg}")
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "data_type": type(data).__name__
            })
            return
       
        if len(data) == 0:
            error_msg = "No data to save (empty array)"
            yield self.create_text_message(f"{error_msg}")
            yield self.create_json_message({
                "status": "error",
                "error": error_msg
            })
            return
       
        # Валідація кожного елемента
        validated_data = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                error_msg = f"Invalid item at index {i}: must be an object"
                yield self.create_text_message(f"{error_msg}")
                yield self.create_json_message({
                    "status": "error",
                    "error": error_msg,
                    "index": i,
                    "item": item
                })
                return
           
            # Перевіряємо обов'язкові поля
            if 'sentence' not in item:
                error_msg = f"Missing 'sentence' field at index {i}"
                yield self.create_text_message(f"{error_msg}")
                yield self.create_json_message({
                    "status": "error",
                    "error": error_msg,
                    "index": i
                })
                return
           
            if 'word' not in item:
                error_msg = f"Missing 'word' field at index {i}"
                yield self.create_text_message(f"{error_msg}")
                yield self.create_json_message({
                    "status": "error",
                    "error": error_msg,
                    "index": i
                })
                return
           
            if 'directed_at_person' not in item:
                error_msg = f"Missing 'directed_at_person' field at index {i}"
                yield self.create_text_message(f"{error_msg}")
                yield self.create_json_message({
                    "status": "error",
                    "error": error_msg,
                    "index": i
                })
                return
           
            # Підготовка валідованого об'єкту
            validated_item = {
                'sentence': item['sentence'],
                'word': item['word'],
                'directed_at_person': item['directed_at_person'],
                'person_name': item.get('person_name')  # може бути None або відсутній
            }
            validated_data.append(validated_item)
       
        # Отримуємо credentials (встановлені користувачем)
        credentials = self.runtime.credentials
       
        try:
            # Зберігаємо всі речення в базу
            inserted_count = save_sentences_batch(credentials, user_id, validated_data)
           
            # Формуємо повідомлення про успіх
            success_message = f"Successfully saved {inserted_count} sentence(s) for user {user_id}"
           
            # Додаємо деталі перших 3 речень для інформативності
            if inserted_count > 0:
                sample_count = min(3, len(validated_data))
                sample_messages = []
                for i in range(sample_count):
                    item = validated_data[i]
                    sample_msg = f"\n  {i+1}. '{item['sentence']}' -> word: '{item['word']}'"
                    if item['directed_at_person']:
                        person = item['person_name'] or "someone"
                        sample_msg += f" (directed at {person})"
                    sample_messages.append(sample_msg)
               
                success_message += "\n\nExamples saved:" + "".join(sample_messages)
               
                if len(validated_data) > 3:
                    success_message += f"\n  ... and {len(validated_data) - 3} more"
           
            yield self.create_text_message(success_message)
           
            # Повертаємо JSON для подальшого використання
            yield self.create_json_message({
                "status": "success",
                "user_id": user_id,
                "total_saved": inserted_count,
                "total_received": len(validated_data),
                "data": validated_data  # повертаємо валідовані дані для підтвердження
            })
           
        except psycopg2.Error as e:
            error_msg = f"Database error: {str(e)}"
            yield self.create_text_message(f"{error_msg}")
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "user_id": user_id,
                "attempted_to_save": len(validated_data)
            })
           
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            yield self.create_text_message(f"{error_msg}")
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "user_id": user_id,
                "attempted_to_save": len(validated_data)
            })
