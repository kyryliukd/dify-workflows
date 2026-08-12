from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

from utils.db_utils import execute_select


class QuerySelectTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        query = tool_parameters.get("query", "").strip()
        credentials = self.runtime.credentials
        
        # Перевірка, що це SELECT
        if not query.lower().startswith('select'):
            error_msg = "Only SELECT queries are allowed in query_select tool"
            yield self.create_text_message(error_msg)
            yield self.create_json_message({
                "status": "error",
                "error": error_msg,
                "query": query
            })
            return
        
        try:
            rows = execute_select(credentials, query)
            
            yield self.create_text_message(
                f"SELECT query executed. Returned {len(rows)} row(s)."
            )
            
            yield self.create_json_message({
                "status": "success",
                "type": "select",
                "rows": rows,
                "row_count": len(rows)
            })
            
        except Exception as e:
            yield self.create_text_message(f"Error: {str(e)}")
            yield self.create_json_message({
                "status": "error",
                "error": str(e),
                "query": query
            })