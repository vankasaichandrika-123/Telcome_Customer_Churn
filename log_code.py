'''
In this file we are going to write the log code
'''
import logging
import sys
import os

def setup_logging(script_name): # script_name = main
    try:
        logger = logging.getLogger(script_name)
        if not logger.handlers:
            logger.setLevel(logging.DEBUG)  # Debug | info | error | warning | critical
            # Create a file handler for the script
            os.makedirs(
                r'D:\ML_Projects\AI-Customer-Retention-Prediction\logs',
                exist_ok=True
            )

            handler = logging.FileHandler(
                f'D:\\ML_Projects\\AI-Customer-Retention-Prediction\\logs\\{script_name}.log',
                mode='w'
            )
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.propagate = False

        return logger

    except Exception as e:
        error_lineno, error_type, error_message = sys.exc_info()
        print(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")
