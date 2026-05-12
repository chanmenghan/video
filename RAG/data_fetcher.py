"""
AKShare 金融数据爬取模块
======================

AKShare 是开源的金融数据库，支持股票、期货、期权、宏观等多种数据

安装: pip install akshare
文档: https://akshare.akfamily.xyz/
"""

import akshare as ak
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json


class AKShareDataFetcher:
    """AKShare 数据获取器"""

    def __init__(self):
        self.last_update = None

    def get_stock_realtime_quote(self, symbol: str = "000001") -> Dict:
        """
        获取股票实时行情

        Args:
            symbol: 股票代码，如 "000001"（平安银行）、"600000"（浦发银行）

        Returns:
            包含实时行情的字典
        """
        try:
            df = ak.stock_zh_a_spot_em()
            stock_data = df[df['代码'] == symbol]

            if stock_data.empty:
                return {"error": f"未找到股票 {symbol} 的数据"}

            row = stock_data.iloc[0]
            return {
                "股票代码": symbol,
                "股票名称": row.get('名称', 'N/A'),
                "最新价": row.get('最新价', 'N/A'),
                "涨跌幅": row.get('涨跌幅', 'N/A'),
                "涨跌额": row.get('涨跌额', 'N/A'),
                "成交量": row.get('成交量', 'N/A'),
                "成交额": row.get('成交额', 'N/A'),
                "最高": row.get('最高', 'N/A'),
                "最低": row.get('最低', 'N/A'),
                "今开": row.get('今开', 'N/A'),
                "昨收": row.get('昨收', 'N/A'),
                "市值": row.get('总市值', 'N/A'),
                "市盈率": row.get('市盈率-动态', 'N/A'),
                "数据时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        except Exception as e:
            return {"error": f"获取股票 {symbol} 数据失败: {str(e)}"}

    def get_stock_history(self, symbol: str = "000001", period: str = "daily",
                         start_date: str = None, end_date: str = None) -> List[Dict]:
        """
        获取股票历史 K 线数据

        Args:
            symbol: 股票代码
            period: K 线周期 "daily"/"weekly"/"monthly"
            start_date: 开始日期 "YYYYMMDD"
            end_date: 结束日期 "YYYYMMDD"

        Returns:
            历史 K 线数据列表
        """
        try:
            if start_date is None:
                start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
            if end_date is None:
                end_date = datetime.now().strftime("%Y%m%d")

            df = ak.stock_zh_a_hist(symbol=symbol, period=period,
                                    start_date=start_date, end_date=end_date,
                                    adjust="qfq")

            records = []
            for _, row in df.iterrows():
                records.append({
                    "日期": str(row.get('日期', '')),
                    "开盘": float(row.get('开盘', 0)),
                    "收盘": float(row.get('收盘', 0)),
                    "最高": float(row.get('最高', 0)),
                    "最低": float(row.get('最低', 0)),
                    "成交量": int(row.get('成交量', 0)),
                    "成交额": float(row.get('成交额', 0)),
                    "涨跌幅": float(row.get('涨跌幅', 0)),
                    "涨跌额": float(row.get('涨跌额', 0)),
                    "换手率": float(row.get('换手率', 0))
                })

            return records
        except Exception as e:
            return [{"error": f"获取股票 {symbol} 历史数据失败: {str(e)}"}]

    def get_stock_financial_report(self, symbol: str = "000001") -> Dict:
        """
        获取股票财务报表（利润表、资产负债表、现金流量表）

        Args:
            symbol: 股票代码

        Returns:
            财务报表数据
        """
        try:
            financial_data = {}

            profit_df = ak.stock_financial_analysis_indicator(symbol=symbol, start_year="2020")
            if not profit_df.empty:
                latest = profit_df.iloc[0]
                financial_data["盈利能力"] = {
                    "ROE（净资产收益率）": f"{latest.get('净资产收益率(%)', 'N/A')}%",
                    "毛利率": f"{latest.get('销售毛利率(%)', 'N/A')}%",
                    "净利率": f"{latest.get('销售净利率(%)', 'N/A')}%"
                }

            debt_df = ak.stock_financial_analysis_indicator(symbol=symbol, start_year="2020")
            if not debt_df.empty:
                latest = debt_df.iloc[0]
                financial_data["偿债能力"] = {
                    "资产负债率": f"{latest.get('资产负债率(%)', 'N/A')}%",
                    "流动比率": latest.get('流动比率', 'N/A'),
                    "速动比率": latest.get('速动比率', 'N/A')
                }

            return financial_data
        except Exception as e:
            return {"error": f"获取财务报表失败: {str(e)}"}

    def get_macro_data(self) -> Dict:
        """
        获取宏观数据（CPI、PPI、GDP、M2等）

        Returns:
            宏观经济数据
        """
        try:
            macro_data = {}

            cpi_df = ak.macro_china_cpi()
            if not cpi_df.empty:
                macro_data["CPI（居民消费价格指数）"] = cpi_df.tail(12).to_dict('records')

            ppi_df = ak.macro_china_ppi()
            if not ppi_df.empty:
                macro_data["PPI（工业生产者出厂价格指数）"] = ppi_df.tail(12).to_dict('records')

            m2_df = ak.macro_china_m2()
            if not m2_df.empty:
                macro_data["M2（广义货币）"] = m2_df.tail(12).to_dict('records')

            return macro_data
        except Exception as e:
            return {"error": f"获取宏观数据失败: {str(e)}"}

    def get_Index_data(self, symbol: str = "000001") -> List[Dict]:
        """
        获取指数行情数据

        Args:
            symbol: 指数代码，如 "000001"（上证指数）、"399001"（深证成指）

        Returns:
            指数数据列表
        """
        try:
            df = ak.index_zh_a_hist(symbol=symbol, period="daily",
                                    start_date=(datetime.now() - timedelta(days=365)).strftime("%Y%m%d"),
                                    end_date=datetime.now().strftime("%Y%m%d"))

            records = []
            for _, row in df.iterrows():
                records.append({
                    "日期": str(row.get('日期', '')),
                    "开盘": float(row.get('开盘', 0)),
                    "收盘": float(row.get('收盘', 0)),
                    "最高": float(row.get('最高', 0)),
                    "最低": float(row.get('最低', 0)),
                    "成交量": int(row.get('成交量', 0)),
                    "成交额": float(row.get('成交额', 0)),
                    "涨跌幅": float(row.get('涨跌幅', 0))
                })

            return records
        except Exception as e:
            return [{"error": f"获取指数数据失败: {str(e)}"}]

    def get_stock_news(self, symbol: str = "000001", days: int = 7) -> List[Dict]:
        """
        获取股票新闻

        Args:
            symbol: 股票代码
            days: 最近几天新闻

        Returns:
            新闻列表
        """
        try:
            news_df = ak.stock_news_em(symbol=symbol)
            if news_df.empty:
                return []

            news_df['发布时间'] = pd.to_datetime(news_df['发布时间'])
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_news = news_df[news_df['发布时间'] >= cutoff_date]

            return [
                {
                    "标题": row.get('新闻标题', ''),
                    "发布时间": str(row.get('发布时间', '')),
                    "来源": row.get('文章来源', ''),
                    "内容": row.get('新闻内容', '')[:500]
                }
                for _, row in recent_news.head(20).iterrows()
            ]
        except Exception as e:
            return [{"error": f"获取新闻失败: {str(e)}"}]

    def search_stock_info(self, keyword: str) -> List[Dict]:
        """
        搜索股票信息

        Args:
            keyword: 搜索关键词（股票名称或代码）

        Returns:
            匹配的股票列表
        """
        try:
            df = ak.stock_zh_a_spot_em()
            mask = df['名称'].str.contains(keyword, na=False) | df['代码'].str.contains(keyword, na=False)
            results = df[mask].head(10)

            return [
                {
                    "代码": row.get('代码', ''),
                    "名称": row.get('名称', ''),
                    "现价": row.get('最新价', 'N/A'),
                    "涨跌幅": f"{row.get('涨跌幅', 'N/A')}%"
                }
                for _, row in results.iterrows()
            ]
        except Exception as e:
            return [{"error": f"搜索失败: {str(e)}"}]

    def get_market_sentiment(self) -> Dict:
        """
        获取市场情绪指标（涨跌停数量、成交量、北向资金等）

        Returns:
            市场情绪数据
        """
        try:
            sentiment = {}

            limit_up_df = ak.stock_zt_pool_em(date=datetime.now().strftime("%Y%m%d"))
            sentiment["涨停数量"] = len(limit_up_df) if not limit_up_df.empty else 0

            limit_down_df = ak.stock_zt_pool_strong_em(date=datetime.now().strftime("%Y%m%d"))
            sentiment["跌停数量"] = len(limit_down_df) if not limit_down_df.empty else 0

            north_df = ak.stock_em_hsgt_north_net_flow_in(indicator="沪深港通北向资金近5日")
            if not north_df.empty:
                sentiment["北向资金净流入"] = north_df.iloc[-5:].to_dict('records')

            return sentiment
        except Exception as e:
            return {"error": f"获取市场情绪失败: {str(e)}"}


if __name__ == "__main__":
    fetcher = AKShareDataFetcher()

    print("=" * 50)
    print("AKShare 数据获取测试")
    print("=" * 50)

    print("\n1. 股票实时行情（平安银行 000001）:")
    print(fetcher.get_stock_realtime_quote("000001"))

    print("\n2. 上证指数数据:")
    index_data = fetcher.get_Index_data("000001")
    if index_data and "error" not in index_data[0]:
        print(f"最近5天: {index_data[-5:]}")

    print("\n3. 搜索股票:")
    print(fetcher.search_stock_info("贵州茅台"))