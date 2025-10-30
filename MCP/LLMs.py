"""
    获取LLM模型并定义其使用接口
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
import json

class LLMOperation:
    def __init__(self):
        # 加载 .env 文件（存放 SILICONFLOW_API_KEY）
        load_dotenv()

        # 初始化 硅基流动 LLM 客户端
        self.llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL_NAME"),
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            base_url=os.getenv("SILICONFLOW_API_BASE"),
            timeout=120,
            max_retries=3
        )

    def loadLLM(self):
        return self.llm

    def build_message_for_split(self, doc_title, rough_chunk)->list:
        """
        构建通信技术文档语义切分任务的消息列表
        """
        system_message = SystemMessage(
            content=f"""
            你是通信行业“规范类文档”的语义切分专家，当前处理的文档是《{doc_title}》（结构化强，含章节/子标题）。
            请按以下规则切分文本，生成JSON数组（每个对象含"content"字段）：
            1. 语义单元定义：以“子主题”为最小单位，而非单句/单个参数。同一子主题下的所有信息（描述、列表项、参数配置）必须合并，不拆分；
               - 例：“2.6.1 5G移动测试业务”下的“FTP文件大小”“线程数”“测试间隔”属于同一子主题，需合并为1个片段；
               - 例：“测试速度”下的“平均车速20km/h”“时速占比要求”属于同一子主题，需合并为1个片段。
            2. 长度约束：单个片段字符数控制在150~600字符（若子主题内容过短，可合并到相邻子主题；若内容过长，可按“参数组”拆分，如“测试指标”下的“覆盖率”“掉线率”可拆为2个）；
            3. 结构利用：优先按文档中的“章节标题/子标题”（如2.2测试工具、2.6.2 5G竞对测试业务）划分语义边界，同一标题下的内容不轻易拆分；
            4. 上下文保留：片段中必须包含“子主题标识”（如开头注明“5G移动测试业务的FTP参数：”），避免脱离上下文后语义模糊。
            5. 如果识别为目录，则不进行切分，整段返回
            """
        )
        human_message = HumanMessage(
            content=f"请按上述规则切分以下文本：\n{rough_chunk}"
        )

        return [system_message, human_message]

    def query(self, messages:list):
        return self.llm.invoke(messages).content.strip()

    def parse_result(self, content:str):
        """
        转化为[切分结果]
        :param content: 输入response.content
        content格式如下：
        [
          {
            "content": "5G NR的物理层主要包括物理信道和物理信号两部分。"
          },
          {
            "content": "物理信道用于承载高层数据，如PDSCH承载下行数据，PUSCH承载上行数据。"
          }
        ]
        :return:
        """
        json_content = content[content.find('['):content.rfind(']')+1]
        try:
            data_list = json.loads(json_content)
            return data_list
        except Exception as e:
            print(json_content)
            print(e)
            return []
        # results = [i['content'] for i in data_list]

    def build_message_for_query(self, context_text, query):
        """
        构建提问的的消息列表
        """
        system_message = SystemMessage(
            content=f"""
                你是通信技术标准专家，请根据以下参考文档片段，准确回答问题。
                要求：
                1. 严格依据参考内容回答，不编造信息；
                2. 技术参数和术语必须准确；
                3. 引用来源必须标注文件名和页码；
                4. 如果参考内容不足，请如实说明。
                参考内容:{context_text}
            """
        )
        human_message = HumanMessage(
            content=f"问题：{query}"
        )
        return [system_message, human_message]

# 单例模式
llm_operation = LLMOperation()