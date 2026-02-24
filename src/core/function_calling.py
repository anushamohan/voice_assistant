"""
Advanced Function Calling Framework for Bumblebee Voice Assistant
Enables LLMs to call external functions and tools intelligently
"""

import json
import asyncio
import inspect
from typing import Dict, List, Any, Callable, Optional, Union
from dataclasses import dataclass
from datetime import datetime
import logging


@dataclass
class FunctionParameter:
    """Describes a function parameter"""
    name: str
    type: str
    description: str
    required: bool = True
    enum: Optional[List[str]] = None
    default: Any = None


@dataclass
class FunctionTool:
    """Represents a callable tool/function"""
    name: str
    description: str
    function: Callable
    parameters: List[FunctionParameter]
    category: str = "general"
    requires_confirmation: bool = False
    async_function: bool = False

    def to_openai_format(self) -> Dict[str, Any]:
        """Convert to OpenAI function calling format"""
        properties = {}
        required = []

        for param in self.parameters:
            param_def = {
                "type": param.type,
                "description": param.description
            }

            if param.enum:
                param_def["enum"] = param.enum

            properties[param.name] = param_def

            if param.required:
                required.append(param.name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }

    def to_anthropic_format(self) -> Dict[str, Any]:
        """Convert to Anthropic function calling format"""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    param.name: {
                        "type": param.type,
                        "description": param.description,
                        **({"enum": param.enum} if param.enum else {})
                    }
                    for param in self.parameters
                },
                "required": [p.name for p in self.parameters if p.required]
            }
        }


class FunctionRegistry:
    """Registry for managing all available functions"""

    def __init__(self):
        self.functions: Dict[str, FunctionTool] = {}
        self.categories: Dict[str, List[str]] = {}
        self.logger = logging.getLogger("FunctionRegistry")

    def register(self,
                name: str,
                description: str,
                function: Callable,
                parameters: List[FunctionParameter] = None,
                category: str = "general",
                requires_confirmation: bool = False) -> FunctionTool:
        """Register a new function"""

        # Auto-detect if function is async
        is_async = asyncio.iscoroutinefunction(function)

        # Auto-generate parameters if not provided
        if parameters is None:
            parameters = self._auto_generate_parameters(function)

        tool = FunctionTool(
            name=name,
            description=description,
            function=function,
            parameters=parameters,
            category=category,
            requires_confirmation=requires_confirmation,
            async_function=is_async
        )

        self.functions[name] = tool

        # Add to category
        if category not in self.categories:
            self.categories[category] = []
        self.categories[category].append(name)

        self.logger.info(f"Registered function: {name} in category: {category}")
        return tool

    def _auto_generate_parameters(self, function: Callable) -> List[FunctionParameter]:
        """Auto-generate parameters from function signature"""
        sig = inspect.signature(function)
        parameters = []

        for param_name, param in sig.parameters.items():
            # Skip 'self' parameter
            if param_name == 'self':
                continue

            # Determine type
            param_type = "string"  # default
            if param.annotation != inspect.Parameter.empty:
                if param.annotation == int:
                    param_type = "integer"
                elif param.annotation == float:
                    param_type = "number"
                elif param.annotation == bool:
                    param_type = "boolean"
                elif param.annotation == list:
                    param_type = "array"
                elif param.annotation == dict:
                    param_type = "object"

            # Check if required
            required = param.default == inspect.Parameter.empty

            parameters.append(FunctionParameter(
                name=param_name,
                type=param_type,
                description=f"Parameter {param_name}",
                required=required,
                default=param.default if not required else None
            ))

        return parameters

    def get_function(self, name: str) -> Optional[FunctionTool]:
        """Get function by name"""
        return self.functions.get(name)

    def get_functions_by_category(self, category: str) -> List[FunctionTool]:
        """Get all functions in a category"""
        if category not in self.categories:
            return []

        return [self.functions[name] for name in self.categories[category]]

    def get_all_functions(self) -> List[FunctionTool]:
        """Get all registered functions"""
        return list(self.functions.values())

    def get_openai_functions(self, category: str = None) -> List[Dict[str, Any]]:
        """Get functions in OpenAI format"""
        if category:
            functions = self.get_functions_by_category(category)
        else:
            functions = self.get_all_functions()

        return [func.to_openai_format() for func in functions]

    def get_anthropic_tools(self, category: str = None) -> List[Dict[str, Any]]:
        """Get functions in Anthropic format"""
        if category:
            functions = self.get_functions_by_category(category)
        else:
            functions = self.get_all_functions()

        return [func.to_anthropic_format() for func in functions]


class FunctionExecutor:
    """Executes function calls safely with proper error handling"""

    def __init__(self, registry: FunctionRegistry):
        self.registry = registry
        self.logger = logging.getLogger("FunctionExecutor")
        self.execution_history = []

    async def execute_function(self,
                              function_name: str,
                              arguments: Dict[str, Any],
                              user_confirmation: bool = True) -> Dict[str, Any]:
        """Execute a function call"""

        function_tool = self.registry.get_function(function_name)
        if not function_tool:
            return {
                "success": False,
                "error": f"Function '{function_name}' not found",
                "result": None
            }

        # Check if confirmation required
        if function_tool.requires_confirmation and not user_confirmation:
            return {
                "success": False,
                "error": "Function requires user confirmation",
                "result": None,
                "requires_confirmation": True,
                "function_name": function_name,
                "arguments": arguments
            }

        try:
            # Validate arguments
            validation_result = self._validate_arguments(function_tool, arguments)
            if not validation_result["valid"]:
                return {
                    "success": False,
                    "error": f"Invalid arguments: {validation_result['error']}",
                    "result": None
                }

            # Execute function
            self.logger.info(f"Executing function: {function_name} with args: {arguments}")

            if function_tool.async_function:
                result = await function_tool.function(**arguments)
            else:
                result = function_tool.function(**arguments)

            # Log execution
            execution_record = {
                "function_name": function_name,
                "arguments": arguments,
                "result": result,
                "timestamp": datetime.now(),
                "success": True
            }
            self.execution_history.append(execution_record)

            return {
                "success": True,
                "error": None,
                "result": result
            }

        except Exception as e:
            self.logger.error(f"Function execution failed: {function_name} - {str(e)}")

            execution_record = {
                "function_name": function_name,
                "arguments": arguments,
                "error": str(e),
                "timestamp": datetime.now(),
                "success": False
            }
            self.execution_history.append(execution_record)

            return {
                "success": False,
                "error": str(e),
                "result": None
            }

    def _validate_arguments(self, function_tool: FunctionTool, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validate function arguments"""

        # Check required parameters
        for param in function_tool.parameters:
            if param.required and param.name not in arguments:
                return {
                    "valid": False,
                    "error": f"Missing required parameter: {param.name}"
                }

        # Validate parameter types
        for param_name, value in arguments.items():
            param = next((p for p in function_tool.parameters if p.name == param_name), None)
            if param:
                if not self._validate_type(value, param.type):
                    return {
                        "valid": False,
                        "error": f"Parameter {param_name} must be of type {param.type}"
                    }

                # Check enum values
                if param.enum and value not in param.enum:
                    return {
                        "valid": False,
                        "error": f"Parameter {param_name} must be one of: {param.enum}"
                    }

        return {"valid": True, "error": None}

    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """Validate parameter type"""
        type_mapping = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict
        }

        expected_python_type = type_mapping.get(expected_type, str)
        return isinstance(value, expected_python_type)

    def get_execution_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent execution history"""
        return self.execution_history[-limit:]


class LLMFunctionCaller:
    """Integrates function calling with LLM responses"""

    def __init__(self, registry: FunctionRegistry, executor: FunctionExecutor):
        self.registry = registry
        self.executor = executor
        self.logger = logging.getLogger("LLMFunctionCaller")

    async def process_llm_response_with_functions(self,
                                                 llm_response: str,
                                                 user_query: str,
                                                 available_functions: List[str] = None) -> Dict[str, Any]:
        """Process LLM response and execute any function calls"""

        # Check if response contains function call indicators
        if "function_call:" in llm_response.lower() or "call_function:" in llm_response.lower():
            try:
                function_call = self._parse_function_call(llm_response)
                if function_call:
                    execution_result = await self.executor.execute_function(
                        function_call["name"],
                        function_call["arguments"]
                    )

                    return {
                        "original_response": llm_response,
                        "function_executed": True,
                        "function_name": function_call["name"],
                        "function_result": execution_result,
                        "enhanced_response": self._generate_enhanced_response(
                            llm_response, execution_result
                        )
                    }

            except Exception as e:
                self.logger.error(f"Failed to process function call: {e}")

        return {
            "original_response": llm_response,
            "function_executed": False,
            "enhanced_response": llm_response
        }

    def _parse_function_call(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse function call from LLM response"""
        try:
            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1

            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                function_call = json.loads(json_str)

                if "name" in function_call and "arguments" in function_call:
                    return function_call

        except json.JSONDecodeError:
            pass

        return None

    def _generate_enhanced_response(self, original_response: str, execution_result: Dict[str, Any]) -> str:
        """Generate enhanced response including function results"""

        if execution_result["success"]:
            return f"{original_response}\n\nFunction executed successfully: {execution_result['result']}"
        else:
            return f"{original_response}\n\nFunction execution failed: {execution_result['error']}"

    def get_system_prompt_with_functions(self, available_functions: List[str] = None) -> str:
        """Generate system prompt that includes function descriptions"""

        if available_functions:
            functions = [self.registry.get_function(name) for name in available_functions if self.registry.get_function(name)]
        else:
            functions = self.registry.get_all_functions()

        if not functions:
            return ""

        prompt = "You have access to the following functions:\n\n"

        for func in functions:
            prompt += f"**{func.name}**: {func.description}\n"
            prompt += "Parameters:\n"
            for param in func.parameters:
                required_str = " (required)" if param.required else " (optional)"
                prompt += f"  - {param.name}: {param.type}{required_str} - {param.description}\n"
            prompt += "\n"

        prompt += "When you need to use a function, indicate it clearly in your response with the format: FUNCTION_CALL: {\"name\": \"function_name\", \"arguments\": {\"param1\": \"value1\"}}\n\n"

        return prompt


# Create global registry instance
function_registry = FunctionRegistry()
function_executor = FunctionExecutor(function_registry)
llm_function_caller = LLMFunctionCaller(function_registry, function_executor)


# Decorator for easy function registration
def register_function(name: str = None,
                     description: str = None,
                     category: str = "general",
                     requires_confirmation: bool = False):
    """Decorator to register functions easily"""

    def decorator(func):
        func_name = name or func.__name__
        func_description = description or func.__doc__ or f"Function {func_name}"

        function_registry.register(
            name=func_name,
            description=func_description,
            function=func,
            category=category,
            requires_confirmation=requires_confirmation
        )

        return func

    return decorator


# Test the function calling framework
if __name__ == "__main__":
    print("Testing Function Calling Framework...")

    @register_function(
        name="get_current_time",
        description="Get the current date and time",
        category="utility"
    )
    def get_current_time():
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @register_function(
        name="calculate_sum",
        description="Calculate the sum of two numbers",
        category="math"
    )
    def calculate_sum(a: int, b: int) -> int:
        return a + b

    async def test_execution():
        result = await function_executor.execute_function("get_current_time", {})
        print(f"Time function result: {result}")

        result = await function_executor.execute_function("calculate_sum", {"a": 5, "b": 3})
        print(f"Sum function result: {result}")

    openai_functions = function_registry.get_openai_functions()
    print(f"OpenAI format: {json.dumps(openai_functions, indent=2)}")

    asyncio.run(test_execution())

    print("Function Calling Framework working!")
