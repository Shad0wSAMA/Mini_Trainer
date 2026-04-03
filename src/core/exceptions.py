class ProjectError(Exception):
    """Baseline Exception for this project"""

class ConfigError(ProjectError):
    """Exception related to configuration file"""