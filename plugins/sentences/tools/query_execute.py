from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

from utils.db_utils import execute_non_select


class QueryExecuteTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        query = tool_parameters.get("query", "").strip()
        credentials = self.runtime.credentials
        
        # Перевірка, що це НЕ SELECT
        if query.lower().startswith('select'):
            error_msg = "SELECT queries must use query_select tool, not query_execute"
            yield self.create_text_message(error_msg)
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "query": query
            })
            return
        
        try:
            result = execute_non_select(credentials, query)
            
            if result["type"] == "dml":
                # INSERT/UPDATE/DELETE
                yield self.create_text_message(
                    f"Query executed. {result['rowcount']} row(s) affected."
                )
                yield self.create_json_message({
                    "status": "success",
                    "type": "dml",
                    "rows_affected": result["rowcount"]
                })
            else:
                # DDL: CREATE/DROP/ALTER
                yield self.create_text_message(result["message"])
                yield self.create_json_message({
                    "status": "success",
                    "type": "ddl",
                    "message": result["message"]
                })
            
        except Exception as e:
            yield self.create_text_message(f"Error: {str(e)}")
            yield self.create_json_message({
                "status": "error",
                "error": str(e),
                "query": query
            })