from pathlib import Path

import RMS.ConfigReader as cr


def test_last_uploaded_platepar_config_default_and_override(tmp_path):
    template = (Path(__file__).resolve().parents[1] / ".config").read_text()
    option = "last_uploaded_platepar: LastUploadedPlatepar"
    assert option in template
    assert cr.Config().last_uploaded_platepar == "LastUploadedPlatepar"

    config_path = tmp_path / ".config"
    config_path.write_text(template)
    assert cr.parse(str(config_path)).last_uploaded_platepar == "LastUploadedPlatepar"

    config_path.write_text(template.replace(option, "last_uploaded_platepar: custom.cal"))
    assert cr.parse(str(config_path)).last_uploaded_platepar == "custom.cal"

    config_path.write_text(template.replace(option, ""))
    assert cr.parse(str(config_path)).last_uploaded_platepar == "LastUploadedPlatepar"
