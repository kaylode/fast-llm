wget https://github.com/mozilla-ai/llamafile/releases/download/0.9.3/llamafile-0.9.3.zip
unzip llamafile-0.9.3.zip -d ./
rm llamafile-0.9.3.zip

# keep only necessary files
# llamafile-0.9.3/bin/
# |--llamafile 
# |--llamafile-convert 
# |--llamafile-tokenize 
# |--llamafiler 
# |--zipalign
# |--llamafile-quantize (Optional)