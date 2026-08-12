from typing import Any

from dify_plugin import ToolProvider
from dify_plugin.errors.tool import ToolProviderCredentialValidationError
import psycopg2
from utils.db_utils import validate_connection

class SentencesProvider(ToolProvider):
    def _validate_credentials(self, credentials: dict[str, Any]) -> None:
        """
        Валідація підключення до бази даних
        """
        try:
            # Перевіряємо, чи всі необхідні поля присутні
            required_fields = ['db_host', 'db_port', 'db_name', 'db_user', 'db_password']
            for field in required_fields:
                if not credentials.get(field):
                    raise ToolProviderCredentialValidationError(f"Missing required field: {field}")
           
            # Тестуємо з'єднання
            validate_connection(credentials)
           
        except psycopg2.Error as e:
            raise ToolProviderCredentialValidationError(f"Database connection error: {str(e)}")
        except Exception as e:
            raise ToolProviderCredentialValidationError(f"Validation error: {str(e)}")