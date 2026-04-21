import hmac
import base64
import json
import time
from typing import Any, Dict, Optional


class BitgetSigner:
    """
    Bitget API签名工具类
    处理Bitget API请求的签名生成和参数格式化
    """

    def __init__(self, api_secret: str):
        """
        初始化签名器

        Args:
            api_secret: Bitget API密钥
        """
        self.api_secret = api_secret

    @staticmethod
    def get_timestamp() -> int:
        """
        获取当前时间戳（毫秒）

        Returns:
            当前时间戳（毫秒）
        """
        return int(time.time() * 1000)

    def sign(self, message: str) -> str:
        """
        生成签名

        Args:
            message: 待签名的消息字符串

        Returns:
            Base64编码的签名字符串
        """
        mac = hmac.new(
            bytes(self.api_secret, encoding="utf8"),
            bytes(message, encoding="utf-8"),
            digestmod="sha256",
        )
        digest = mac.digest()
        return base64.b64encode(digest).decode("utf-8")

    def pre_hash(
        self, timestamp: int, method: str, request_path: str, body: str = ""
    ) -> str:
        """
        构建待签名的消息字符串

        Args:
            timestamp: 时间戳
            method: HTTP方法（GET/POST等）
            request_path: 请求路径
            body: 请求体（默认为空字符串）

        Returns:
            待签名的消息字符串
        """
        return str(timestamp) + str.upper(method) + request_path + body

    def parse_params_to_str(
        self, params: Dict[str, Any], sort_params: bool = True
    ) -> str:
        """
        将参数字典转换为查询字符串

        Args:
            params: 参数字典
            sort_params: 是否按键名排序（默认True）

        Returns:
            查询字符串（包含?前缀，如果有参数的话）
        """
        if not isinstance(params, dict) or not params:
            return ""

        param_list = [(key, val) for key, val in params.items()]

        if sort_params:
            param_list.sort(key=lambda x: x[0])

        query_string = self._to_query_with_no_encode(param_list)

        if not query_string:
            return ""

        return "?" + query_string

    def _to_query_with_no_encode(self, params: list) -> str:
        """
        将参数列表转换为查询字符串（不进行URL编码）

        Args:
            params: 参数元组列表

        Returns:
            查询字符串（不包含?前缀）
        """
        if not params:
            return ""

        query_parts = []
        for key, value in params:
            query_parts.append(f"{key}={value}")

        return "&".join(query_parts)

    def create_signature(
        self,
        method: str,
        request_path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        timestamp: Optional[int] = None,
    ) -> Dict[str, str]:
        """
        创建完整的签名信息

        Args:
            method: HTTP方法
            request_path: 请求路径
            params: URL参数（用于GET请求）
            body: 请求体（用于POST请求）
            timestamp: 时间戳（可选，默认使用当前时间）

        Returns:
            包含签名和时间戳的字典
        """
        if timestamp is None:
            timestamp = self.get_timestamp()

        # 处理GET请求的参数
        if method.upper() == "GET" and params:
            request_path += self.parse_params_to_str(params)
            body_str = ""
        else:
            # 使用默认格式的JSON，与原始代码保持一致
            body_str = json.dumps(body) if body else ""

        # 生成待签名消息
        message = self.pre_hash(timestamp, method, request_path, body_str)

        # 生成签名
        signature = self.sign(message)

        return {
            "signature": signature,
            "timestamp": str(timestamp),
            "message": message,  # 用于调试
        }

    def create_signature_for_post(
        self,
        request_path: str,
        body: Dict[str, Any],
        timestamp: Optional[int] = None,
    ) -> str:
        """
        创建POST请求的签名

        Args:
            request_path: 请求路径
            body: 请求体
            timestamp: 时间戳（可选，默认使用当前时间）

        Returns:
            包含签名和时间戳的字典
        """
        return self.create_signature(
            method="POST",
            request_path=request_path,
            body=body,
            timestamp=timestamp,
        )["signature"]

    def create_signature_for_get(
        self,
        request_path: str,
        params: Dict[str, Any],
        timestamp: Optional[int] = None,
    ) -> str:
        """
        创建GET请求的签名

        Args:
            request_path: 请求路径
            params: URL参数
            timestamp: 时间戳（可选，默认使用当前时间）

        Returns:
            包含签名和时间戳的字典
        """
        return self.create_signature(
            method="GET",
            request_path=request_path,
            params=params,
            timestamp=timestamp,
        )["signature"]


def create_bitget_signer(api_secret: str) -> BitgetSigner:
    """
    工厂函数：创建Bitget签名器实例

    Args:
        api_secret: Bitget API密钥

    Returns:
        BitgetSigner实例
    """
    return BitgetSigner(api_secret)


if __name__ == "__main__":
    # 示例用法
    API_SECRET_KEY = "your_secret_key_here"

    # 创建签名器
    signer = BitgetSigner(API_SECRET_KEY)

    # POST请求示例
    post_params = {
        "symbol": "TRXUSDT",
        "marginCoin": "USDT",
        "price": 0.0555,
        "size": 551,
        "side": "buy",
        "orderType": "limit",
        "force": "normal",
    }

    post_signature_info = signer.create_signature(
        method="POST", request_path="/api/v2/mix/order/place-order", body=post_params
    )
    print("POST签名:", post_signature_info["signature"])

    # GET请求示例
    get_params = {"symbol": "TRXUSDT", "marginCoin": "USDT"}

    get_signature_info = signer.create_signature(
        method="GET", request_path="/api/v2/mix/account/account", params=get_params
    )
    print("GET签名:", get_signature_info["signature"])
