import os
import pdfplumber
from typing import Dict, Optional, List
from datetime import datetime


class ResumeParser:
    def __init__(self, resume_dir: str = None):
        if resume_dir is None:
            resume_dir = os.path.join(os.path.dirname(__file__), "data", "resumes")
        self.resume_dir = resume_dir
        os.makedirs(resume_dir, exist_ok=True)

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        return text.strip()

    def parse_resume(self, pdf_path: str) -> Dict:
        text = self.extract_text_from_pdf(pdf_path)
        if not text:
            return {"error": "无法从PDF中提取文本"}

        candidate_info = {
            "file_name": os.path.basename(pdf_path),
            "file_path": pdf_path,
            "upload_time": datetime.now().isoformat(),
            "raw_text": text,
            "extracted_info": {}
        }

        extracted = self._extract_structured_info(text)
        candidate_info["extracted_info"] = extracted

        return candidate_info

    def _extract_structured_info(self, text: str) -> Dict:
        lines = text.split("\n")
        lines = [line.strip() for line in lines if line.strip()]

        info = {
            "name": self._extract_name(lines),
            "phone": self._extract_phone(text),
            "email": self._extract_email(text),
            "education": self._extract_education(text),
            "work_experience": self._extract_work_experience(text),
            "skills": self._extract_skills(text),
            "self_evaluation": self._extract_self_evaluation(text)
        }

        return info

    def _extract_name(self, lines: List[str]) -> Optional[str]:
        if not lines:
            return None

        for line in lines[:5]:
            if any(keyword in line for keyword in ["简历", "CV", "Resume", "个人简历"]):
                continue

            if 2 <= len(line) <= 4 and not any(c.isdigit() for c in line):
                return line

        return lines[0] if lines else None

    def _extract_phone(self, text: str) -> Optional[str]:
        import re
        phone_pattern = r'1[3-9]\d{9}'
        match = re.search(phone_pattern, text)
        return match.group(0) if match else None

    def _extract_email(self, text: str) -> Optional[str]:
        import re
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        match = re.search(email_pattern, text)
        return match.group(0) if match else None

    def _extract_education(self, text: str) -> List[Dict]:
        education = []
        education_keywords = ["本科", "硕士", "博士", "大专", "学士", "MBA", "EMBA"]

        lines = text.split("\n")
        for i, line in enumerate(lines):
            if any(keyword in line for keyword in education_keywords):
                context = line
                if i + 1 < len(lines):
                    context += " " + lines[i + 1]
                education.append({
                    "description": context
                })

        return education[:5]

    def _extract_work_experience(self, text: str) -> List[Dict]:
        experience = []
        exp_keywords = ["工作经历", "职业经历", "工作经历", "任职", "公司"]

        lines = text.split("\n")
        capture = False
        current_exp = []

        for line in lines:
            if any(keyword in line for keyword in exp_keywords):
                capture = True
                current_exp = [line]
            elif capture:
                if line.strip() and not any(k in line for k in ["技能", "证书", "爱好", "自我"]):
                    current_exp.append(line)
                else:
                    if current_exp:
                        experience.append({
                            "description": " ".join(current_exp[:3])
                        })
                        current_exp = []
                    capture = False

        if current_exp:
            experience.append({"description": " ".join(current_exp[:3])})

        return experience[:5]

    def _extract_skills(self, text: str) -> List[str]:
        skills = []
        skill_keywords = [
            "亚马逊", "Amazon", "TikTok", "Shopee", "Lazada", "eBay",
            "Python", "Excel", "数据分析", "选品", "广告投放", "SEO",
            "英语", "CET", "雅思", "托福", "日语", "韩语",
            "SKU", "FBA", "FBM", "Listing", "ERP", "CRM"
        ]

        text_lower = text.lower()
        for skill in skill_keywords:
            if skill.lower() in text_lower:
                skills.append(skill)

        return list(set(skills))

    def _extract_self_evaluation(self, text: str) -> Optional[str]:
        eval_keywords = ["自我评价", "自我介绍", "个人简介", "关于我"]

        lines = text.split("\n")
        for i, line in enumerate(lines):
            if any(keyword in line for keyword in eval_keywords):
                if i + 1 < len(lines):
                    return lines[i + 1]

        return None

    def save_parsed_resume(self, parsed_data: Dict, output_path: str = None) -> str:
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = parsed_data.get("extracted_info", {}).get("name", "unknown")
            output_path = os.path.join(self.resume_dir, f"{name}_{timestamp}.json")

        import json
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(parsed_data, f, ensure_ascii=False, indent=2)

        return output_path
