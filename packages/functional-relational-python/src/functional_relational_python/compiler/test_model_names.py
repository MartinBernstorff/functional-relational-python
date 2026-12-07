import pydantic
import pytest
from hypothesis import given
from hypothesis import strategies as st
from safe_result import Err, Ok

from functional_relational_python.compiler import compiler, diagnostics
from functional_relational_python.compiler.model_names import (
    CandidateName,
    FunctionName,
    InvalidFieldName,
    InvalidModelName,
    InvalidNestedModelName,
    ModelName,
    ModelNames,
    ViewModelNames,
)
from functional_relational_python.entity_graph.entity_graph import (
    EntityGraph,
    FieldName,
)
from functional_relational_python.entity_graph.id import Id, IdBase, OneToOneMarker
from functional_relational_python.pipeline import ir, steps
from functional_relational_python.pipeline.ir import NestedModelName
from functional_relational_python.pipeline.views import View, ViewName
from functional_relational_python.support.diagnostic import DiagnosticMessage


class Text(pydantic.RootModel[str], frozen=True):
    pass


class DepartmentId(Id[int]):
    pass


class Department(pydantic.BaseModel):
    id: DepartmentId
    name: Text


class Employee(pydantic.BaseModel):
    name: Text
    department_id: DepartmentId


class Keyworded(pydantic.BaseModel):
    """`class_id` would resolve to `class`, a keyword."""

    class_id: DepartmentId


# A Reference whose name is no identifier, so its nested model's name is none either.
Hyphenated = pydantic.create_model("Hyphenated", **{"head-office": (DepartmentId, ...)})


class MemberId(Id[int]):
    pass


class Member(pydantic.BaseModel):
    """An Entity referencing Department twice, so a Department has its Members."""

    id: MemberId
    name: Text
    department_id: DepartmentId
    previous_department_id: DepartmentId


class PurchaseId(Id[int]):
    pass


class Purchase(pydantic.BaseModel):
    """An Entity whose plural `singular` cannot undo: `purchases`."""

    id: PurchaseId
    department_id: DepartmentId


def graph() -> EntityGraph:
    return EntityGraph.build(
        [Department, Member, Purchase], IdBase.fake(), OneToOneMarker.fake()
    ).unwrap()


def compiled_names(
    view: View,
) -> ViewModelNames | tuple[diagnostics.CompileDiagnostic, ...]:
    match compiler.compile_views(graph(), [view]):
        case Ok(compiled):
            return compiled.views[0].names
        case Err(error):
            return error.diagnostics


def names(model: ModelName, function: FunctionName) -> ViewModelNames:
    return ViewModelNames(model=ModelNames(name=model, nested={}), function=function)


def view_named(name: ViewName) -> View:
    return View(
        name=name,
        query=steps.from_(Employee),
    )


def renaming_to(new: FieldName) -> View:
    return View(
        name=ViewName.fake(),
        query=steps.from_(
            Employee, steps.rename(FieldName("name"), new), steps.omit(new)
        ),
    )


def invalid_field(
    from_model: type[pydantic.BaseModel], field: FieldName
) -> InvalidFieldName:
    return InvalidFieldName(
        view=ViewName.fake(),
        from_model=ir.FromModelName(from_model.__name__),
        field=field,
    )


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        (
            view_named(ViewName("CompanyPublic")),
            names(ModelName("CompanyPublic"), FunctionName("company_public")),
        ),
        (
            view_named(ViewName("Company2Public")),
            names(ModelName("Company2Public"), FunctionName("company2_public")),
        ),
        (
            view_named(ViewName("HTTPServer")),
            names(ModelName("HTTPServer"), FunctionName("httpserver")),
        ),
        (
            View(
                name=ViewName("EmployeeOverview"),
                query=steps.from_(
                    Employee,
                    steps.resolve(steps.references(), steps.omit(FieldName("name"))),
                ),
            ),
            ViewModelNames(
                model=ModelNames(
                    name=ModelName("EmployeeOverview"),
                    nested={
                        FieldName("department"): ModelNames(
                            name=ModelName("Department"), nested={}
                        )
                    },
                ),
                function=FunctionName("employee_overview"),
            ),
        ),
        *(
            (view_named(ViewName(name)), (InvalidModelName(view=ViewName(name)),))
            for name in ["None", "True", "False"]
        ),
        (
            view_named(ViewName("Class")),
            names(ModelName("Class"), FunctionName("class_")),
        ),
        (
            view_named(ViewName("not a class")),
            (InvalidModelName(view=ViewName("not a class")),),
        ),
        *(
            (renaming_to(FieldName(new)), (invalid_field(Employee, FieldName(new)),))
            for new in [
                "_private",
                "class",
                "not-an-identifier",
                "json",
                "model_config",
            ]
        ),
        (
            View(
                name=ViewName.fake(),
                query=steps.from_(Keyworded, steps.resolve(steps.references())),
            ),
            (invalid_field(Keyworded, FieldName("class")),),
        ),
        (
            View(
                name=ViewName.fake(),
                query=steps.from_(
                    Hyphenated,
                    steps.resolve(steps.references(), steps.omit(FieldName("name"))),
                ),
            ),
            (
                InvalidNestedModelName(
                    view=ViewName.fake(),
                    field=FieldName("head-office"),
                    name=CandidateName("Head-office"),
                    step=ir.CreatingStep("resolve(head-office)"),
                ),
            ),
        ),
    ],
    ids=[
        "model-and-function",
        "digit-before-capital",
        "acronym",
        "nested-model",
        "view-named-None",
        "view-named-True",
        "view-named-False",
        "function-is-keyword",
        "not-a-class-name",
        "field-private",
        "field-keyword",
        "field-not-an-identifier",
        "field-shadows-basemodel",
        "field-reserved",
        "resolved-field-keyword",
        "nested-model-not-an-identifier",
    ],
)
def test_the_names_a_view_gets_or_why_it_cannot_have_them(
    view: View, expected: ViewModelNames | tuple[diagnostics.CompileDiagnostic, ...]
) -> None:
    assert compiled_names(view) == expected


def test_a_compile_defect_and_an_invalid_view_name_are_reported_together() -> None:
    unknown = FieldName("nmae")
    defective = View(
        name=ViewName.fake(),
        query=steps.from_(Employee, steps.omit(unknown)),
    )
    badly_named = view_named(ViewName("not-a-class"))

    match compiler.compile_views(graph(), [defective, badly_named]):
        case Ok(compiled):
            pytest.fail(f"expected diagnostics, got {compiled}")
        case Err(error):
            assert error.diagnostics == (
                diagnostics.UnknownField(
                    owner=defective.name,
                    from_model=ir.FromModelName("Employee"),
                    field=unknown,
                    valid=tuple(map(FieldName, Employee.model_fields)),
                ),
                InvalidModelName(view=badly_named.name),
            )


def test_a_view_that_does_not_compile_still_reports_its_invalid_name() -> None:
    unknown = FieldName("nmae")
    view = View(
        name=ViewName("None"),
        query=steps.from_(Employee, steps.omit(unknown)),
    )

    assert compiled_names(view) == (
        diagnostics.UnknownField(
            owner=view.name,
            from_model=ir.FromModelName("Employee"),
            field=unknown,
            valid=tuple(map(FieldName, Employee.model_fields)),
        ),
        InvalidModelName(view=view.name),
    )


@pytest.mark.parametrize(
    ("diagnostic", "message"),
    [
        (
            InvalidModelName(view=ViewName("not a class")),
            "not a class: the name is not a valid Python class name.",
        ),
        (
            InvalidNestedModelName(
                view=ViewName("CompanySummary"),
                field=FieldName("head-office"),
                name=CandidateName("Head-office"),
                step=ir.CreatingStep("resolve(head-office)"),
            ),
            (
                "CompanySummary.head-office: the nested model would be named "
                "'Head-office', which is not a valid Python class name. Set "
                "model_name= on resolve(head-office)."
            ),
        ),
        (
            InvalidFieldName(
                view=ViewName("KeywordedView"),
                from_model=ir.FromModelName("Keyworded"),
                field=FieldName("class"),
            ),
            (
                "KeywordedView: 'class' cannot be a field name. A field name is a "
                "Python identifier that is not a keyword, does not start with '_', "
                "and is not an attribute of pydantic.BaseModel."
            ),
        ),
    ],
    ids=["model", "nested-model", "field"],
)
def test_a_name_diagnostic_message_names_the_offending_values(
    diagnostic: diagnostics.CompileDiagnostic, message: str
) -> None:
    assert diagnostic.describe() == DiagnosticMessage(message)


@pytest.mark.parametrize(
    ("singular", "plural"),
    [
        ("ad", "ads"),
        ("category", "categories"),
        ("day", "days"),
        ("box", "boxes"),
        ("status", "statuses"),
        ("quiz", "quizes"),
        ("batch", "batches"),
        ("wish", "wishes"),
        ("ad_category", "ad_categories"),
    ],
)
def test_the_plural_of_a_name(singular: str, plural: str) -> None:
    assert CandidateName(singular).plural() == CandidateName(plural)


def nested_names(
    view: View,
) -> tuple[ModelName, ...] | tuple[diagnostics.CompileDiagnostic, ...]:
    """The names of the models nested in `view`'s model, or its diagnostics."""
    match compiled_names(view):
        case ViewModelNames(model=model):
            return tuple(nested.name for nested in model.nested.values())
        case reported:
            return reported


def nesting(*then: steps.Step) -> View:
    return View(name=ViewName.fake(), query=steps.from_(Department, *then))


def resolving_member(*then: steps.Step) -> View:
    return View(
        name=ViewName.fake(),
        query=steps.from_(
            Member,
            steps.omit(FieldName("previous_department_id")),
            steps.resolve(steps.references(), steps.omit(FieldName("name"))),
            *then,
        ),
    )


def by_title(field: FieldName) -> NestedModelName:
    return NestedModelName(field.root.title())


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        (resolving_member(), (ModelName("Department"),)),
        (
            nesting(steps.reverse_via(Member, FieldName("department_id"))),
            (ModelName("Member"),),
        ),
        (nesting(steps.reverse(Purchase)), (ModelName("Purchase"),)),
        (
            nesting(steps.reverse(Purchase, name=FieldName("orders"))),
            (ModelName("Order"),),
        ),
        (
            View(
                name=ViewName.fake(),
                query=steps.from_(
                    Member,
                    steps.omit(FieldName("previous_department_id")),
                    steps.resolve(
                        steps.references(),
                        steps.omit(FieldName("name")),
                        model_name=NestedModelName("Unit"),
                    ),
                ),
            ),
            (ModelName("Unit"),),
        ),
        (
            nesting(
                steps.reverse_via(
                    Member,
                    FieldName("department_id"),
                    model_name=by_title,
                ),
                steps.rename(FieldName("members"), FieldName("staff")),
            ),
            (ModelName("Staff"),),
        ),
        (
            nesting(
                steps.reverse_via(
                    Member,
                    FieldName("department_id"),
                    name=FieldName("none"),
                )
            ),
            (
                InvalidNestedModelName(
                    view=ViewName.fake(),
                    field=FieldName("none"),
                    name=CandidateName("None"),
                    step=ir.CreatingStep("reverse_via(Member, department_id)"),
                ),
            ),
        ),
    ],
    ids=[
        "resolved-is-named-after-its-field",
        "collection-is-singular",
        "collection-named-by-reverse-is-named-after-its-entity",
        "renamed-collection-is-singular",
        "given-name",
        "function-of-the-final-field-name",
        "short-name-not-a-class-name",
    ],
)
def test_a_nested_model_is_named_after_its_field_unless_given_a_name(
    view: View,
    expected: tuple[ModelName, ...] | tuple[diagnostics.CompileDiagnostic, ...],
) -> None:
    assert nested_names(view) == expected


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        (
            View(
                name=ViewName.fake(),
                query=steps.from_(
                    Member,
                    steps.resolve(
                        steps.references(),
                        steps.omit(FieldName("name")),
                        model_name=NestedModelName("Unit"),
                    ),
                ),
            ),
            (
                diagnostics.ModelNameForSeveralModels(
                    view=ViewName.fake(),
                    step=ir.CreatingStep(
                        "resolve(department_id, previous_department_id)"
                    ),
                    name=NestedModelName("Unit"),
                    fields=(FieldName("department"), FieldName("previous_department")),
                ),
            ),
        ),
        (
            View(
                name=ViewName.fake(),
                query=steps.from_(
                    Member,
                    steps.omit(FieldName("previous_department_id")),
                    steps.resolve(
                        steps.references(), model_name=NestedModelName("Unit")
                    ),
                ),
            ),
            (
                diagnostics.ModelNameWithoutNestedModel(
                    view=ViewName.fake(),
                    step=ir.CreatingStep("resolve(department_id)"),
                ),
            ),
        ),
        (
            nesting(
                steps.reverse_via(
                    Member,
                    FieldName("department_id"),
                    via_field=ir.ViaField.KEEP,
                    model_name=by_title,
                )
            ),
            (
                diagnostics.ModelNameWithoutNestedModel(
                    view=ViewName.fake(),
                    step=ir.CreatingStep("reverse_via(Member, department_id)"),
                ),
            ),
        ),
    ],
    ids=["one-name-for-several", "resolve-without-steps", "reverse-keeping-via"],
)
def test_a_model_name_must_name_exactly_one_nested_model_or_be_a_function(
    view: View, expected: tuple[diagnostics.CompileDiagnostic, ...]
) -> None:
    assert compiled_names(view) == expected


def test_model_name_diagnostics_say_where_to_fix_them() -> None:
    several = diagnostics.ModelNameForSeveralModels(
        view=ViewName("MemberSummary"),
        step=ir.CreatingStep("resolve(department_id, previous_department_id)"),
        name=NestedModelName("Unit"),
        fields=(FieldName("department"), FieldName("previous_department")),
    )
    without = diagnostics.ModelNameWithoutNestedModel(
        view=ViewName("MemberSummary"), step=ir.CreatingStep("resolve(department_id)")
    )

    assert (several.describe(), without.describe()) == (
        DiagnosticMessage(
            "MemberSummary: resolve(department_id, previous_department_id) gives "
            "model_name='Unit' to the models nested in each of department, "
            "previous_department. Give model_name= a function of the field name "
            "instead."
        ),
        DiagnosticMessage(
            "MemberSummary: resolve(department_id) creates no nested model, so "
            "model_name= has nothing to name. Give it steps, or drop model_name=."
        ),
    )


# Endings whose plural another name has too: `ties` is the plural of `tie` and
# `ty`, `buses` of `bus` and `buse`.
@given(
    st.from_regex(r"[a-z][a-z0-9_]*", fullmatch=True).filter(
        lambda name: not name.endswith(("ie", "se", "xe", "ze", "che", "she"))
    )
)
def test_singular_undoes_plural(name: str) -> None:
    candidate = CandidateName(name)

    assert candidate.plural().singular() == candidate


@pytest.mark.parametrize(
    ("plural", "singular"),
    [("ads", "ad"), ("categories", "category"), ("boxes", "box"), ("staff", "staff")],
)
def test_the_singular_of_a_name(plural: str, singular: str) -> None:
    assert CandidateName(plural).singular() == CandidateName(singular)
