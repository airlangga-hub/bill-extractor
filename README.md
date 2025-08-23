# Bill Extractor Web Application
Extract Information from Bill Image.\
Input the participants you want to split bills with.\
The result is displayed in a table format.



https://github.com/user-attachments/assets/737eefdd-c255-44bd-921c-2afc070fc2a1

# How to run code
* Install dependencies
  ```bash
  pip install -r requirements.txt
  ```
* Run streamlit
  ```bash
  streamlit run app/app.py
  ```

# Result Example
The extraction result is displayed in a table format, where the **final_total column** shows how much each person must **pay**.\
The **final_total column** is repetitive, it is NOT accumulative.\
Below is an example of the result.

![screenshot](image/screenshot.png)
