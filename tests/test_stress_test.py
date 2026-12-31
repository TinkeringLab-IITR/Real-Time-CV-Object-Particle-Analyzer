from particle_analyzer.backends import ClassicalBackend
from scripts.stress_test import SCENES, cells, drawn_images, try_kind


class FindsNothing:
    name = "Nothing"

    def segment(self, image):
        return 0 * image.astype("int32")


def test_easy_images_get_a_nearly_perfect_result():
    images = drawn_images(SCENES["Nothing (for comparison)"])[:2]
    score, d50_error = try_kind(ClassicalBackend(), images, 0)
    assert score.recall == score.precision == 1
    assert abs(d50_error) < 0.01


def test_nothing_found_gives_dashes_instead_of_made_up_numbers():
    images = drawn_images(SCENES["Needles"])[:2]
    assert cells(*try_kind(FindsNothing(), images, 0)) == "0% | - | -"


def test_the_true_labels_leave_out_nothing_that_is_drawn():
    for name, scene in SCENES.items():
        [(photo, truth), *_] = drawn_images(scene)
        assert photo.shape == truth.shape, name
        assert truth.max() == scene.particle_count, name
