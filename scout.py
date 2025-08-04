class Scout:
    """
    Discovers new research paradigms from external sources.
    In the future, this class will interact with APIs from arXiv, Papers With Code, etc.
    For now, it returns a mock list of "found" paradigms.
    """
    def find_paradigms(self):
        """
        Returns a list of dictionaries, where each dictionary represents a
        research paradigm that has been "discovered".
        """
        mock_paradigms = [
            {
                "name": "Language Modeling (Transformer)",
                "task_type": "LanguageModeling",
                "model_name": "LearnedEncodingModel",
                "model_source": "models.py",
                "data_loader_name": "get_ptb_data",
                "data_loader_source": "data_loaders.py",
                "description": "A Transformer-based language model trained on the Penn Treebank dataset."
            },
            {
                "name": "Question Answering (BERT)",
                "task_type": "QuestionAnswering",
                "model_name": "BertForQuestionAnswering",
                "model_source": "transformers", # To be loaded from Hugging Face
                "data_loader_name": "get_squad_data",
                "data_loader_source": "data_loaders.py", # To be created
                "description": "A BERT-based model for extractive question answering on the SQuAD dataset."
            }
        ]
        return mock_paradigms
