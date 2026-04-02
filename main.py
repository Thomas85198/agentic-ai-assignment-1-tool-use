import json
import os
from openai import OpenAI
from dotenv import load_dotenv

# 1. Setup & Security
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 2. Mock Functions (金融假資料函式)
def get_exchange_rate(currency_pair: str):
    print(f"[Debug] 執行工具: 查詢匯率 {currency_pair}...")
    data = {"USD_TWD": "32.0", "JPY_TWD": "0.2", "EUR_USD": "1.2"}
    if currency_pair in data:
        return json.dumps({"currency_pair": currency_pair, "rate": data[currency_pair]})
    return json.dumps({"error": "Data not found"})

def get_stock_price(symbol: str):
    print(f"[Debug] 執行工具: 查詢股價 {symbol}...")
    data = {"AAPL": "260.00", "TSLA": "430.00", "NVDA": "190.00"}
    if symbol in data:
        return json.dumps({"symbol": symbol, "price": data[symbol]})
    return json.dumps({"error": "Data not found"})

# 3. Function Map (動態對照表)
available_functions = {
    "get_exchange_rate": get_exchange_rate,
    "get_stock_price": get_stock_price,
}

# 4. Tool Schemas (工具說明書，開啟 strict 模式)
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Get exchange rate for a currency pair",
            "parameters": {
                "type": "object",
                "properties": {
                    "currency_pair": {"type": "string", "description": "e.g., USD_TWD"}
                },
                "required": ["currency_pair"],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get stock price for a symbol",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "e.g., AAPL"}
                },
                "required": ["symbol"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
]

def run_agent():
    # 5. System Prompt (設定金融助理人設)
    messages = [
        {"role": "system", "content": "You are a Financial Assistant. You help users with exchange rates and stock prices."}
    ]
    
    print("Agent Started. Type 'exit' to quit.")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        messages.append({"role": "user", "content": user_input})

        # 第一次呼叫 LLM
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        response_msg = response.choices[0].message
        tool_calls = response_msg.tool_calls

        if tool_calls:
            # 記住 LLM 想呼叫工具的想法
            messages.append(response_msg)
            
            # 6. 處理 Parallel Tool Calls (核心迴圈)
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                # 透過 Function Map 找出對應的函式並執行
                function_to_call = available_functions.get(function_name)
                
                if function_to_call:
                    try:
                        tool_result = function_to_call(**function_args)
                    except Exception as e:
                        tool_result = json.dumps({"error": str(e)})
                else:
                    tool_result = json.dumps({"error": "Function not found"})
                
                # 將工具執行的結果存入對話歷史
                messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_result,
                })
            
            # 第二次呼叫 LLM (帶著工具取得的資料，給出最終回答)
            final_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
            final_content = final_response.choices[0].message.content
            print(f"Agent: {final_content}")
            messages.append({"role": "assistant", "content": final_content})
            
        else:
            # 如果不需要呼叫工具，直接印出回答
            print(f"Agent: {response_msg.content}")
            messages.append({"role": "assistant", "content": response_msg.content})

if __name__ == "__main__":
    run_agent()