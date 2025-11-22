from typing import *
import regex
import json
import re
import ast

class ResponseParser:

    def clean_text(self, text):
        return text.strip('\\')
    
    def literal(self, text):
        parsed_dict = ast.literal_eval(text)
        return parsed_dict
    
    def fix_json(self, text):
        pattern = regex.compile(r'\{(?:[^{}]|(?R))*\}')
        json_texts = pattern.findall(text)
        
        # If no complete JSON found, try to fix missing closing brackets
        if not json_texts:
            # Count opening and closing braces
            open_braces = text.count('{')
            close_braces = text.count('}')
            
            # If we have more opening braces, add missing closing braces
            if open_braces > close_braces:
                missing_braces = open_braces - close_braces
                _text = text + '\n}' * missing_braces
                # Try to find JSON again after fixing
                json_texts = pattern.findall(_text)
                try:
                    json.loads(json_texts[0])
                except:
                    _text = text + '\"\n' + '}' * missing_braces
                    json_texts = pattern.findall(_text)
        
        if json_texts:
            s = re.sub(r'"(.+)":\s+"(.+)",', self.escape_unescaped_quotes, json_texts[0])
            s = self.get_rid_of_trailing_comma(s)
            return s
        
        # If still no JSON found, return original text
        return text
    
    def escape_unescaped_quotes(self, matchobj):
        (name,val) = matchobj.groups()
        val = re.sub(r'([^\\])"',r'\1\\"', val)
        return '"%s": "%s",' % (name, val)

    def get_rid_of_trailing_comma(self, s):
        return re.sub(r',(\s+)}',r'\1}',s)

    def parse_json(self, text:str, llm=None, json_schema:Dict=None):
        text = self.clean_text(text)
        pattern = regex.compile(r'\{(?:[^{}]|(?R))*\}')
        json_texts = pattern.findall(text)

        if not json_texts:
            json_texts = pattern.findall(self.fix_json(text))

        if len(json_texts) > 0:
            json_lists = []
            for text in json_texts:
                try:
                    json_lists.append(json.loads(self.fix_json(text)))
                except:
                    try:
                        json_lists.append(json.loads(text))
                    except:
                        try:
                            json_lists.append(ast.literal_eval(text))
                        except:
                            continue
        else:
            json_lists = []

        if len(json_lists) == 0:
            try:
                json_lists = [self.literal(text)]
            except:
                json_lists = []

        if len(json_lists) == 0:
            if llm is not None:
                try:
                    json_lists = self.parse_json_with_llm(llm, text,json_schema=json_schema)
                except:
                    json_lists = []

        if len(json_lists) == 1: 
            return [json_lists[0]]

        return json_lists

    def json2string(self, json_dict):
        return str(json.dumps(json_dict, sort_keys=True, indent=4))