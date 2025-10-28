import datetime
import json
import os.path
import re
import hashlib
from typing import List, Dict, Tuple
import markdown_it
from langchain_core.prompts import PromptTemplate
from markdown_it.token import Token
import frontmatter  # 解析MD的YAML头信息
from langchain_core.documents import Document
import pandas as pd
from MCP.LLMs import llm_operation
from data_prepare.cleanHTML import clean_txt


class UniversalMDSplitter:
    """
    普适性MD文档语义切分器：
    1. 基于MD原生结构（标题、段落、列表、表格、代码块）识别语义单元
    2. 确保每个单元语义完整，可独立作为检索单元
    3. 自动提取元数据（标题层级、单元类型、来源等）
    """
    def __init__(self):
        # 初始化MD解析器，支持常见MD元素
        self.md_parser = markdown_it.MarkdownIt(
            "commonmark",
            {"breaks": True, "html": True}
        ).enable(["table", "list", "fence", "strikethrough"])  # 启用主流MD特性

    def load_and_parse_md(self, md_path: str) -> Tuple[Dict, List[Token]]:
        """加载MD文件并解析为元数据和AST令牌"""
        # 对原文档进行清理
        clean_txt(md_path)
        # 1. 解析YAML头（如---title: xxx---）
        md_content = frontmatter.load(md_path)
        # yaml_meta = md_content.metadata  # 文档级元数据（标题、作者、版本等）
        doc_type = os.path.dirname(md_path).split("\\")[-1]
        # print(doc_type)
        fname = os.path.basename(md_path)
        cur_date = datetime.datetime.now().date()
        yaml_meta = {
            "doc_type":doc_type,
            "title":fname,
            "create_time":cur_date
        }
        md_text = md_content.content    # MD正文内容

        # 2. 解析正文为AST令牌（Token），每个Token对应一个MD元素
        tokens = self.md_parser.parse(md_text)
        return yaml_meta, tokens

    def split_into_semantic_units(self,
                                 yaml_meta: Dict,
                                 tokens: List[Token],
                                 min_content_length: int = 10  # 过滤过短单元
                                 ) -> List[Document]:
        """将AST令牌切分为语义完整的单元"""
        semantic_units = []  # 存储最终的语义单元
        current_context = {  # 当前单元的上下文信息
            "heading_hierarchy": [],  # 标题层级（如[h1, h2, h3]）
            "current_h1": "",         # 当前h2标题（中粒度主题）
            "current_h2": "",         # 当前h2标题（中粒度主题）
            "current_h3": "",          # 当前h3标题（细粒度主题）
            "current_h4": "",         # 当前h4标题（细粒度主题）
            "current_h5": "",         # 当前h5标题（细粒度主题）
        }

        # 遍历所有Token，识别并提取语义单元
        i = 0
        last_content = ""
        while i < len(tokens):
            token = tokens[i]

            # 1. 处理标题（更新上下文，不直接作为单元，除非是独立标题单元）
            if token.type == "heading_open":
                self._update_heading_context(token, tokens, i, current_context)
                i += self._get_token_group_length(tokens, i, "heading")  # 跳过标题组

            # 2. 处理段落（单个段落作为独立单元）
            elif token.type == "paragraph_open":
                para_content = self._extract_paragraph_content(tokens, i)
                if para_content and len(para_content) >= min_content_length:
                    unit = self._build_document_unit(
                        content=para_content,
                        unit_type="paragraph",
                        context=current_context,
                        yaml_meta=yaml_meta
                    )
                    semantic_units.append(unit)
                i += self._get_token_group_length(tokens, i, "paragraph")  # 跳过段落组
                last_content = para_content

            # 3. 处理列表（同一列表的所有项作为一个单元）
            elif token.type in ["bullet_list_open", "ordered_list_open"]:
                list_type = "bullet_list" if token.type == "bullet_list_open" else "ordered_list"
                list_content = self._extract_list_content(tokens, i)
                if list_content and len(list_content) >= min_content_length:
                    unit = self._build_document_unit(
                        content=list_content,
                        unit_type=list_type,
                        context=current_context,
                        yaml_meta=yaml_meta
                    )
                    semantic_units.append(unit)
                i += self._get_token_group_length(tokens, i, "list")  # 跳过列表组
                last_content = list_content

            # 4. 处理表格（完整表格作为独立单元）
            elif token.type == "table_open":
                table_content = self._extract_table_content(tokens, i, prev_semantic_unit=last_content)
                # return {
                #     "json_data": json_data,
                #     "enhanced_text": enhanced_text
                # }
                json_data = table_content['json_data']
                enhanced_text = table_content['enhanced_text']
                if enhanced_text and len(enhanced_text) >= min_content_length:
                    unit = self._build_document_unit(
                        content=enhanced_text,
                        unit_type="table",
                        context=current_context,
                        yaml_meta=yaml_meta,
                        json_data=json_data
                    )
                    semantic_units.append(unit)
                i += self._get_token_group_length(tokens, i, "table")  # 跳过表格组
                last_content = ""

            # 5. 处理代码块（完整代码块作为独立单元）
            elif token.type == "fence":
                code_content = self._extract_code_content(token)
                if code_content and len(code_content) >= min_content_length:
                    unit = self._build_document_unit(
                        content=code_content,
                        unit_type="code_block",
                        context=current_context,
                        yaml_meta=yaml_meta
                    )
                    semantic_units.append(unit)
                i += 2  # fence有2个token（open和close）
                last_content = ""
            # 6. 跳过其他类型token（如换行、空行）
            else:
                i += 1

        return semantic_units

    # ------------------- 辅助方法：提取各类内容 -------------------
    def _update_heading_context(self, token: Token, tokens: List[Token], idx: int, context: Dict):
        """更新标题上下文（记录当前h2、h3标题）"""
        heading_level = int(token.tag[1])  # h1→1, h2→2, ...
        # 提取标题文本（inline token）
        inline_token = next((t for t in tokens[idx:] if t.type == "inline"), None)
        heading_text = inline_token.content.strip() if inline_token else ""

        # 更新标题层级
        if heading_level == 1:
            context["current_h1"] = heading_text
        elif heading_level == 2:
            context["current_h2"] = heading_text
            context["current_h3"] = ""  # h2更新时重置h3
        elif heading_level == 3:
            context["current_h3"] = heading_text
        elif heading_level == 4:
            context["current_h4"] = heading_text
        elif heading_level == 5:
            context["current_h5"] = heading_text

    def _extract_paragraph_content(self, tokens: List[Token], idx: int) -> str:
        """提取段落内容"""
        inline_token = next((t for t in tokens[idx:] if t.type == "inline"), None)
        return inline_token.content.strip() if inline_token else ""

    def _extract_list_content(self, tokens: List[Token], idx: int) -> str:
        """提取列表内容（合并同一列表的所有项）"""
        list_items = []
        i = idx
        list_type = tokens[i].type  # bullet_list_open / ordered_list_open
        list_close_type = list_type.replace("open", "close")

        # 遍历列表内的token，收集列表项
        while i < len(tokens) and tokens[i].type != list_close_type:
            if tokens[i].type == "list_item_open":
                # 提取列表项文本（inline token）
                inline_token = next((t for t in tokens[i:] if t.type == "inline"), None)
                item_text = inline_token.content.strip() if inline_token else ""
                # 区分无序列表（-）和有序列表（1.）
                prefix = "- " if list_type == "bullet_list_open" else "1. "
                list_items.append(f"{prefix}{item_text}")
            i += 1

        return "\n".join(list_items)

    def _extract_table_content(self,
                              tokens: List[Token],
                              idx: int,
                              prev_semantic_unit: str = ""  # 新增：表格的上一个语义单元（上下文）
                             ) -> dict[str, str]:
        """
        提取表格内容并处理：
        1. 转换为JSON格式（结构化数据）
        2. 结合上下文调用LLM生成增强自然语言描述
        返回：包含"json_data"和"enhanced_text"的字典
        """
        # ------------------- 步骤1：提取表格原始内容，转换为JSON -------------------
        table_lines = []
        table_heads = []
        i = idx
        # 收集表格所有行的内容（inline token的content，含|分隔符）
        th_count = 0
        in_th = True    # 代表当前单元格位于表头
        while i < len(tokens) and tokens[i].type != "table_close":
            if tokens[i].type == "inline":
                line = tokens[i].content.strip()
                if line:  # 过滤空行
                    line = line
                else:
                    line = " "
                if in_th:
                    th_count += 1
                    table_heads.append(line)
                else:
                    table_lines.append(line)

            if tokens[i].type == "thead_close":
                in_th = False
            i += 1

        Lines = []
        for i in range(int(len(table_lines)/th_count)):
            Lines.append(table_lines[i*th_count:(i + 1)*th_count])
        table_data_pd = pd.DataFrame(Lines, columns=table_heads)
        # print(table_data_pd.to_json(orient="records", force_ascii=False))
        json_data = table_data_pd.to_json(orient="records", force_ascii=False)
        # 处理表格为JSON（处理表头和数据行）

        # ------------------- 步骤2：调用LLM，结合上下文生成增强文本 -------------------
        enhanced_text = self._call_llm_for_table(
            table_json=json_data,
            context=prev_semantic_unit
        )

        # print(enhanced_text)

        # 返回结构化数据和增强文本
        return {
            "json_data": json_data,
            "enhanced_text": enhanced_text
        }

    def _extract_code_content(self, token: Token) -> str:
        """提取代码块内容（保留语言标识）"""
        code_lang = token.info.strip()  # 代码语言（如python、json）
        code_content = token.content.strip()
        return f"```{code_lang}\n{code_content}\n```" if code_lang else f"```\n{code_content}\n```"

    # ------------------- 辅助方法：工具函数 -------------------
    def _get_token_group_length(self, tokens: List[Token], idx: int, group_type: str) -> int:
        """获取一个Token组的长度（如标题组、段落组包含的token数量）"""
        if group_type == "heading":
            return 3  # heading_open + inline + heading_close
        elif group_type == "paragraph":
            return 2  # paragraph_open + paragraph_close（inline已单独处理）
        elif group_type == "list":
            # 找到列表结束的token，计算长度
            list_open_type = tokens[idx].type
            list_close_type = list_open_type.replace("open", "close")
            for i in range(idx, len(tokens)):
                if tokens[i].type == list_close_type:
                    return i - idx + 1
            return 2  # 默认长度
        elif group_type == "table":
            # 找到表格结束的token，计算长度
            for i in range(idx, len(tokens)):
                if tokens[i].type == "table_close":
                    return i - idx + 1
            return 2  # 默认长度
        return 1

    def _build_document_unit(self, content: str, unit_type: str, context: Dict, yaml_meta: Dict, json_data=None) -> Document:
        """构建LangChain Document对象，包含丰富元数据"""
        # 生成唯一ID（基于内容哈希+类型）
        content_hash = hashlib.md5(content[:100].encode()).hexdigest()[:8]
        unit_id = f"md_{unit_type}_{content_hash}"

        structured_data_type = "table_records"
        if json_data is None:
            structured_data_type = ""
        # 元数据：包含检索所需的关键信息
        metadata = {
            "unit_id": unit_id,
            "unit_type": unit_type,  # 单元类型：paragraph/list/table/code_block
            "parent_h1": context["current_h1"],  # 所属h1标题
            "parent_h2": context["current_h2"],  # 所属h2标题
            "parent_h3": context["current_h3"],  # 所属h3标题
            "parent_h4": context["current_h4"],  # 所属h4标题
            "parent_h5": context["current_h5"],  # 所属h5标题
            'structured_data': json_data,
            "doc_type": yaml_meta.get("doc_type", "unknown_md"),  # 文档来源（如文件名）
            "source": yaml_meta.get("title", "untitled"),   # 文档标题
            "create_time": yaml_meta.get("create_time", "untitled"),   # 文档标题
            "content_length": len(content)  # 内容长度（便于过滤过短单元）
        }

        return Document(page_content=content, metadata=metadata)

    def _call_llm_for_table(self, table_json: str, context: str) -> str:
        """调用LLM生成表格的增强自然语言描述（结合上下文）"""
        # 初始化轻量级LLM（可替换为其他模型）
        llm = llm_operation.loadLLM()

        # 提示词：结合上下文生成表格描述
        prompt = PromptTemplate(
            template="""
            请结合以下上下文，将表格数据转化为自然语言描述：
            1. 先说明表格的核心内容（如“定义了XX场景的XX参数”）；
            2. 清晰列出表格中的关键信息（如“测试业务A的参数为XXX”）；
            3. 关联上下文信息（如“与前文提到的XX要求一致”）；
            4. 语言简洁准确，不超过300字。
            5. 请输出txt文本内容，不要附加md文本格式（如****等）

            上下文：{context}
            表格数据（JSON）：{table_json}
            """,
            input_variables=["context", "table_json"]
        )

        # 调用LLM生成结果
        try:
            response = llm.invoke(prompt.format(context=context, table_json=table_json))
            return response.content.strip()
        except Exception as e:
            # LLM调用失败时，返回原始JSON的文本描述
            return f"表格数据：{table_json}（LLM生成失败：{str(e)}）"



# ------------------- 使用示例 -------------------
def getDocument(md_path = r"D:\Personal_Work\Workspace\RAG\knowledges\md\运营商白皮书\中国电信5G技术白皮书.md"):
    # 1. 初始化切分器
    splitter = UniversalMDSplitter()

    # 2. 加载并解析MD文件（替换为你的MD文件路径）

    yaml_meta, tokens = splitter.load_and_parse_md(md_path)

    # 3. 切分为语义单元（可调整min_content_length过滤过短内容）
    semantic_units = splitter.split_into_semantic_units(
        yaml_meta=yaml_meta,
        tokens=tokens,
        min_content_length=15  # 过滤长度<15的无意义单元
    )

    return semantic_units